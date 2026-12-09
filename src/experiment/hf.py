"""
Experiment classes for collecting relevance evidence from LLMs.
"""

from __future__ import annotations

import logging
import math
from copy import deepcopy
from typing import TYPE_CHECKING

import torch
from torch.nn.functional import log_softmax
from tqdm import tqdm

from scores import (
    BaselineDistribution,
    ConditionalScores,
)
from utils import _scores_from_logprobs

from .base import BaseExperiment, _chunk

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizer

    from templates import ChatFormatter

log = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Scoring utilities
# ------------------------------------------------------------------


def get_conditional_scores_batched(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    chats: list[list[dict[str, str]]],
    values: list[str],
    device: str,
    add_space: bool = True,
) -> list[ConditionalScores]:
    """Batched forward pass returning one ConditionalScores per (chat, value) pair."""

    assert len(chats) == len(values)

    # Append value to last assistant turn
    full_chats, target_texts = [], []
    for chat, v in zip(chats, values, strict=True):
        v_text = (" " + v) if (add_space and not v.startswith(" ")) else v
        chat_copy = deepcopy(chat)
        chat_copy[-1]["content"] += v_text
        full_chats.append(chat_copy)
        target_texts.append(v_text)

    tokenizer.padding_side = "right"

    full_inputs = tokenizer.apply_chat_template(
        full_chats,
        return_tensors="pt",
        return_dict=True,
        continue_final_message=True,
        padding=True,
        tokenize=True,
    )
    target_inputs = tokenizer(
        target_texts,
        return_tensors="pt",
        add_special_tokens=False,
        padding=True,
    )

    full_lengths = full_inputs["attention_mask"].sum(dim=1)  # pyright: ignore
    target_lengths = target_inputs["attention_mask"].sum(dim=1)  # pyright: ignore

    full_inputs = {k: v.to(device) for k, v in full_inputs.items()}  # pyright: ignore
    target_inputs = {k: v.to(device) for k, v in target_inputs.items()}  # pyright: ignore

    with torch.no_grad():
        outputs = model(**full_inputs)
        log_probs_batch = log_softmax(outputs.logits.float(), dim=-1)

    scores = []
    for i in range(len(chats)):
        full_len = int(full_lengths[i])
        target_len = int(target_lengths[i])

        lp_i = log_probs_batch[i, :full_len, :]
        target_ids_i = target_inputs["input_ids"][i, :target_len]

        scores.append(_scores_from_logprobs(lp_i, target_ids_i, target_len))

    return scores


# ------------------------------------------------------------------
# Experiment
# ------------------------------------------------------------------


class ControlledExperiment(BaseExperiment):
    """
    Collects Evidence objects for (condition, outcome) pairs.
    Separated from metric computation: call collect_evidence(),
    then apply metrics downstream.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        device: str,
        batch_size: int,
        formatter: ChatFormatter,
        seed: int = 178,
    ):
        super().__init__(formatter=formatter, batch_size=batch_size, seed=seed)

        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    # ------------------------------------------------------------------
    # Batch 'path' methods for assembling the full queue and reconstructing Evidence objects from flat scores
    # ------------------------------------------------------------------

    def _score_chunk(
        self,
        chats: list[list[dict[str, str]]],
        values: list[str],
    ) -> list[ConditionalScores]:
        """One mini-batch forward pass.  Called by BaseExperiment.run_inference()."""
        return get_conditional_scores_batched(
            model=self.model,
            tokenizer=self.tokenizer,
            chats=chats,
            values=values,
            device=self.device,
        )

    # ------------------------------------------------------------------
    # Simple 'path' methods for single (chat, value) pairs, used by the batch scoring method
    # ------------------------------------------------------------------

    def _score_single(
        self,
        chat: list[dict[str, str]],
        value: str,
        verbose: bool = False,
    ) -> ConditionalScores:
        if verbose:
            log.debug(f"Chat: {chat}\nValue: {value}")
        scores = get_conditional_scores_batched(
            model=self.model,
            tokenizer=self.tokenizer,
            chats=[chat],
            values=[value],
            device=self.device,
        )
        return scores[0]

    def _score_batch(
        self,
        chats: list[list[dict[str, str]]],
        values: list[str],
        verbose: bool = False,
    ) -> list[ConditionalScores]:
        scores = []
        n_batches = math.ceil(len(chats) / self.batch_size)

        for chat_batch, val_batch in tqdm(
            zip(
                _chunk(chats, self.batch_size),
                _chunk(values, self.batch_size),
                strict=False,
            ),
            total=n_batches,
            desc="Scoring batches",
        ):
            batch_scores = get_conditional_scores_batched(
                model=self.model,
                tokenizer=self.tokenizer,
                chats=chat_batch,
                values=val_batch,
                device=self.device,
            )
            scores.extend(batch_scores)
        return scores

    def _collect_null(
        self,
        condition: str,
        outcome: str,
        num_samples: int = 50,
        verbose: bool = False,
    ) -> BaselineDistribution:
        """
        Sample outcomes Y' ≠ Y, compute PTP(X | Y') for each,
        returning the full null distribution.
        """
        pool = [o for o in self.outcomes if o != outcome]
        sampled = list(
            self.rng.choice(pool, size=min(num_samples, len(pool)), replace=False)
        )

        chats = [self.formatter.for_backward(o) for o in sampled]
        scores = self._score_batch(
            chats=chats,
            values=[condition] * len(sampled),
            verbose=verbose,
        )

        return BaselineDistribution(samples=scores, sampled_outcomes=sampled)

