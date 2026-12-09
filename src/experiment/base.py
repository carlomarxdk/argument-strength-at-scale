from __future__ import annotations

import gzip
import json
import logging
import math
import os
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from tqdm import tqdm

from scores import BaselineDistribution, ConditionalScores, Evidence

if TYPE_CHECKING:

    from templates import ChatFormatter


log = logging.getLogger(__name__)


def _chunk(lst: list, size: int):
    for i in range(0, len(lst), size):
        yield lst[i : i + size]


@dataclass
class EvidenceMap:
    """Index map from a flat scores list back to one Evidence object.
    Used during the batch scoring process, where all (chat, value) pairs are scored in one flat list
    and then reconstructed into structured Evidence objects.
    """

    condition: str
    outcome: str
    label: int | str
    null_outcomes: list[str]
    forward_idx: int
    backward_idx: int
    # Indices for the null samples are contiguous, from null_start_idx (inclusive) to null_end_idx (exclusive)
    null_start_idx: int
    null_end_idx: int
    stmt_id: str | None = None


class BaseExperiment(ABC):
    """Abstract base class for running relevance experiments. Each experiment must
    implement the run method, which executes the experiment and returns the
    results. The name property is used for logging and output purposes.
    """

    def __init__(
        self,
        formatter: ChatFormatter,
        batch_size: int = 25,
        seed: int = 178,
    ):
        self.formatter: ChatFormatter = formatter
        self.conditions: list[str] = []
        self.outcomes: list[str] = []
        self.outcome_pools: dict[str, list[str]] = {}

        self._registered: bool = False
        self._assembled: bool = False
        self._batch_size: int = batch_size

        self.queue_chats: list = []
        self.queue_vals: list[str] = []
        self.maps: list[EvidenceMap] = []

        self.rng = np.random.default_rng(seed)


    @property
    def assembled(self) -> bool:
        """Whether the experiment is ready to run inference. register() and assemble() must both be called first."""
        return self._assembled

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def register(
        self,
        conditions: list[str],
        outcomes: list[str],
        outcome_pools: dict[str, list[str]] | None = None,
    ) -> None:
        """Register the full pool of conditions and outcomes for null sampling.
        Args:
            conditions: List of all conditions in the dataset (e.g., object_1, questions)
            outcomes: List of all outcomes in the dataset  (e.g., object_2, answers)
            outcome_pools: Optional per-group outcome pools (e.g. {prop: [obj, ...]})
                for multi-relation datasets. When assemble() is called with a
                matching `groups` list, null outcomes are sampled from the
                pair's own group pool instead of the flat `outcomes` pool.
        This is used for sampling null outcomes Y' ≠ Y when computing relevance metrics.
        """
        self.conditions = conditions
        self.outcomes = outcomes
        self.outcome_pools = outcome_pools or {}
        log.info(f"Registered {len(conditions)} conditions, {len(outcomes)} outcomes.")
        self._registered = True

    def assemble(
        self,
        pairs: list[tuple[str, str, int | str]],
        num_null_samples: int = 50,
        groups: list[str] | None = None,
        stmt_ids: list[str] | None = None,
    ) -> None:
        """Assemble the full queue of chats and values to score, along with index maps
        for reconstruction. For each pair, the queue contains:
          1. forward:  PTP(Y | X)
          2. backward: PTP(X | Y)
          3. nulls:    PTP(X | Y') for num_null_samples sampled Y' ≠ Y

        Args:
            pairs: List of (condition, outcome, label) tuples to run the experiment on.
            num_null_samples: How many Y' ≠ Y to sample for the null distribution.
            groups: Optional per-pair group key (e.g. PopQA's `prop`), aligned with
                `pairs`. When given, null outcomes are sampled from
                `self.outcome_pools[group]` instead of the flat `self.outcomes`
                pool (falling back to it if the group is missing), and the
                matching StatementBuilder is selected via `group=` on the
                formatter (for multi-relation datasets).
            stmt_ids: Optional per-pair stable statement id (e.g.
                PopQAQuadrantLoader's content hash), aligned with `pairs`.
                Carried through to Evidence/output records so scored rows can
                be joined back to the source dataset without matching on the
                (condition, outcome) text.
        """
        self.queue_chats: list = []
        self.queue_vals: list[str] = []
        self.maps: list[EvidenceMap] = []
        for i, (condition, outcome, label) in enumerate(pairs):
            group = groups[i] if groups is not None else None
            stmt_id = stmt_ids[i] if stmt_ids is not None else None
            outcome_pool = (
                self.outcome_pools.get(group, self.outcomes)
                if group is not None
                else self.outcomes
            )
            base_idx = len(self.queue_chats)
            pool = [o for o in outcome_pool if o != outcome]
            null_outcomes = [
                str(o)
                for o in self.rng.choice(
                    pool, size=min(num_null_samples, len(pool)), replace=False
                )
            ]

            # forward: context=condition, value=outcome  → PTP(Y | X)
            self.queue_chats.append(self.formatter.for_forward(condition, group=group))
            self.queue_vals.append(str(outcome))

            # backward: context=outcome, value=condition → PTP(X | Y)
            self.queue_chats.append(self.formatter.for_backward(outcome, group=group))
            self.queue_vals.append(str(condition))

            # nulls: context=null_outcome, value=condition → PTP(X | Y')
            for null_outcome in null_outcomes:
                self.queue_chats.append(
                    self.formatter.for_backward(null_outcome, group=group)
                )
                self.queue_vals.append(str(condition))

            null_end_idx = base_idx + 2 + len(null_outcomes)

            self.maps.append(
                EvidenceMap(
                    condition=condition,
                    outcome=outcome,
                    label=label,
                    null_outcomes=null_outcomes,
                    forward_idx=base_idx,
                    backward_idx=base_idx + 1,
                    null_start_idx=base_idx + 2,
                    null_end_idx=null_end_idx,
                    stmt_id=stmt_id,
                )
            )

        self._assembled = True
        log.info(
            f"Assembled {len(pairs)} pairs to {len(self.queue_chats)} scoring calls."
        )

    # ------------------------------------------------------------------
    # Batch 'path' methods for assembling the full queue and reconstructing Evidence objects from flat scores
    # ------------------------------------------------------------------

    def write_sequence_log(self, log_path: str | Path) -> None:
        """Write a JSONL file logging every (chat, target) pair in the assembled queue.

        Each line is a JSON object that can be cross-referenced with the main output
        TSV by ``tsv_row`` (0-based index).  Fields:

            tsv_row   — row index in the main output TSV (matches position in evidences list)
            condition — X entity
            outcome   — Y entity
            stmt_id   — source dataset's stable statement id, if provided (else null)
            role      — what this entry scores:
                          "forward"                PTP(Y | X)
                          "backward"               PTP(X | Y)
                          "null_<i>"               PTP(X | Y'_i)  i = 0, 1, …
            chat      — list of chat message dicts fed to the model
            target    — target string whose log-prob is computed

        Args:
            log_path: Destination path (created/overwritten; parent dirs created).
        """
        if not self._assembled:
            raise RuntimeError("Must call assemble() before write_sequence_log().")

        Path(log_path).parent.mkdir(parents=True, exist_ok=True)

        with Path(log_path).open("w", encoding="utf-8") as f:
            for tsv_row, m in enumerate(self.maps):
                base: dict = {
                    "tsv_row": tsv_row,
                    "condition": m.condition,
                    "outcome": m.outcome,
                    "stmt_id": m.stmt_id,
                }

                # forward and backward
                for role, idx in [
                    ("forward", m.forward_idx),
                    ("backward", m.backward_idx),
                ]:
                    f.write(
                        json.dumps(
                            {
                                **base,
                                "role": role,
                                "chat": self.queue_chats[idx],
                                "target": self.queue_vals[idx],
                            }
                        )
                        + "\n"
                    )

                # null samples
                for i, null_idx in enumerate(range(m.null_start_idx, m.null_end_idx)):
                    f.write(
                        json.dumps(
                            {
                                **base,
                                "role": f"null_{i}",
                                "chat": self.queue_chats[null_idx],
                                "target": self.queue_vals[null_idx],
                            }
                        )
                        + "\n"
                    )

        log.info(f"Sequence log written to {log_path}")

    def run_inference(
        self,
        checkpoint_path: str | Path | None = None,
    ) -> list[ConditionalScores]:
        """
        Score the assembled queue in mini-batches, with optional checkpointing.

        Calls the backend-specific ``_score_chunk()`` for each mini-batch.
        After every chunk, completed scores are written to ``checkpoint_path``
        (JSON) so a crashed run can resume without re-scoring finished chunks.

        Args:
            checkpoint_path: Path to a JSON checkpoint file.  If the file
                             exists, already-completed chunks are skipped.
                             Pass ``None`` to disable checkpointing.

        Returns:
            Flat list of ``ConditionalScores`` in the same order as
            ``self.queue_chats`` / ``self.queue_vals``.
        """
        if not self._registered or not self._assembled:
            raise RuntimeError(
                "Must call register() and assemble() before run_inference()."
            )

        if checkpoint_path:
            Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

        n_total = len(self.queue_chats)
        n_batches = math.ceil(n_total / self.batch_size)

        # ── load checkpoint ──────────────────────────────────────────────
        # checkpoint schema: JSON Lines (gzip), one line per completed chunk:
        # {"chunk_idx": ..., "scores": [ConditionalScores as dicts]}. Chunks
        # are appended as they finish rather than rewriting the whole file
        # each time. Rewriting a monotonically growing dict on every chunk
        # made checkpoint I/O (and the whole run) quadratic in n_batches.
        done: dict[str, list[dict]] = {}
        if checkpoint_path and Path(checkpoint_path).exists():
            with gzip.open(checkpoint_path, "rt") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    done[str(rec["chunk_idx"])] = rec["scores"]
            log.info(
                f"Resuming from {checkpoint_path}: "
                f"{len(done)}/{n_batches} chunks already completed."
            )

        # Pre-fill scores list; slots for done chunks are restored below
        all_scores: list[ConditionalScores | None] = [None] * n_total
        for chunk_idx_str, chunk_score_dicts in done.items():
            start = int(chunk_idx_str) * self.batch_size
            for j, sd in enumerate(chunk_score_dicts):
                all_scores[start + j] = ConditionalScores(**sd)

        # ── build chunk list so tqdm has a concrete iterable ────────────
        chat_chunks = list(_chunk(self.queue_chats, self.batch_size))
        val_chunks = list(_chunk(self.queue_vals, self.batch_size))

        if os.environ.get("RUNS_ON_CLUSTER", "0") == "1":
            log.info(f"Running on cluster with {n_total} total calls")
            miniters = max(1, n_batches // 10)
        else:
            miniters = 2

        # ── score pending chunks ─────────────────────────────────────────
        for chunk_idx, (chat_batch, val_batch) in enumerate(
            tqdm(
                zip(chat_chunks, val_chunks, strict=False),
                total=n_batches,
                miniters=miniters,
                desc=f"{self.__class__.__name__} inference",
            )
        ):
            if str(chunk_idx) in done:
                continue  # already scored in a previous run

            chunk_scores = self._score_chunk(chat_batch, val_batch)

            # Write back into the flat list
            start = chunk_idx * self.batch_size
            for j, s in enumerate(chunk_scores):
                all_scores[start + j] = s

            # ── checkpoint after every completed chunk ───────────────────
            if checkpoint_path:
                chunk_score_dicts = [asdict(s) for s in chunk_scores]
                done[str(chunk_idx)] = chunk_score_dicts
                with gzip.open(checkpoint_path, "at") as f:
                    f.write(
                        json.dumps(
                            {"chunk_idx": chunk_idx, "scores": chunk_score_dicts}
                        )
                        + "\n"
                    )

        return all_scores  # type: ignore[return-value]  # all slots filled

    @abstractmethod
    def _score_chunk(
        self,
        chats: list[list[dict[str, str]]],
        values: list[str],
    ) -> list[ConditionalScores]:
        """Score one mini-batch of (chat, value) pairs.  Backend-specific."""

    def reconstruct(self, scores: list[ConditionalScores]) -> list[Evidence]:
        """
        Reconstruct full Evidence objects from the flat scores list, using the index maps.

        Args:
            scores: Flat list of ConditionalScores returned by run_inference(), in the
                    same order as self.queue_chats and self.queue_vals.
        Returns:
            List of Evidence objects with all fields (forward, backward,
            null_distribution) populated.
        Raises:
            ValueError: If the number of scores does not match the number of queued chats.
        """
        if self._assembled is False or self._registered is False:
            raise RuntimeError(
                "Must call register() and assemble() before reconstruct()."
            )
        if len(scores) != len(self.queue_chats):
            raise ValueError(
                f"Expected {len(self.queue_chats)} scores, got {len(scores)}."
            )

        evidences = []
        for m in self.maps:
            evidences.append(
                Evidence(
                    condition=m.condition,
                    outcome=m.outcome,
                    forward=scores[m.forward_idx],
                    backward=scores[m.backward_idx],
                    null_distribution=BaselineDistribution(
                        samples=scores[m.null_start_idx : m.null_end_idx],
                        sampled_outcomes=m.null_outcomes,
                    ),
                    stmt_id=m.stmt_id,
                )
            )
        return evidences

    # ------------------------------------------------------------------
    # Simple 'path' methods for single (chat, value) pairs, used by the batch scoring method
    # ------------------------------------------------------------------

    def collect_evidence(
        self,
        condition: str,
        outcome: str,
        num_null_samples: int = 50,
        verbose: bool = False,
        stmt_id: str | None = None,
    ) -> Evidence:
        """
        Collect all raw scores for one (condition, outcome) pair.

        Args:
            condition: X, the conditioning entity
            outcome: Y, the outcome entity
            num_null_samples: How many Y' ≠ Y to sample for the null distribution
            verbose: Log chat messages for debugging
            stmt_id: Optional stable statement id from the source dataset.

        Returns:
            Evidence with forward, backward and null_distribution populated.
        """
        if self._registered is False:
            raise RuntimeError("Must call register() before collect_evidence().")
        forward = self._score_single(
            chat=self.formatter.for_forward(condition),
            value=outcome,
            verbose=verbose,
        )
        backward = self._score_single(
            chat=self.formatter.for_backward(outcome),
            value=condition,
            verbose=verbose,
        )
        null_distribution = self._collect_null(
            condition=condition,
            outcome=outcome,
            num_samples=num_null_samples,
            verbose=verbose,
        )
        return Evidence(
            condition=condition,
            outcome=outcome,
            forward=forward,
            backward=backward,
            null_distribution=null_distribution,
            stmt_id=stmt_id,
        )


    @abstractmethod
    def _score_batch(
        self,
        chats: list[list[dict[str, str]]],
        values: list[str],
        verbose: bool = False,
    ) -> list[ConditionalScores]:  # type: ignore
        raise NotImplementedError("Batch scoring not implemented for BaseExperiment")

    @abstractmethod
    def _score_single(
        self, chat: list[dict[str, str]], value: str, verbose: bool = False
    ) -> ConditionalScores:
        """Score a single (chat, value) pair to get PTP and related metrics."""

    @abstractmethod
    def _collect_null(
        self, condition: str, outcome: str, num_samples: int = 50, verbose: bool = False
    ) -> BaselineDistribution:
        """Collect scores for null outcomes Y' ≠ Y to build the null distribution."""
