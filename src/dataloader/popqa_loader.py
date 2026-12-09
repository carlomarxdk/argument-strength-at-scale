from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from functools import cached_property
from typing import cast

import numpy as np
import pandas as pd
from datasets import DatasetDict, load_dataset

from .base_loader import DataLoader

log = logging.getLogger(__name__)


def _parse_alias_list(raw: object) -> list[str]:
    """Parse a JSON-encoded alias / possible_answers string into a list of strings."""
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if not isinstance(raw, str) or not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return [str(x) for x in parsed] if isinstance(parsed, list) else []


@dataclass
class PopQALoader(DataLoader):
    """Data loader for the PopQA HuggingFace dataset (akariasai/PopQA).

    PopQA ships only affirmative (subj, prop, obj) triples across a single
    "test" split covering 16 relations (`prop`). This loader:

      1. Draws one stratified sample of True rows (proportional to each
         prop's frequency), sized to roughly match ToT's med_indications
         split sizes. This is the only pass over the full ~14k-row pool.
      2. Builds one False row per True row by resampling a distractor `obj`
         from *within the same prop group* of the sampled subset (falling
         back to the full prop pool only if the subset can't supply one),
         so negatives never cross relations.
      3. Splits the combined True+False rows into synthetic train /
         validation / test splits, stratified by prop so every split keeps
         the full relation mix (required for within-split, within-group null
         sampling downstream; see DataLoader.object2_list(group_by='prop')).
    """

    n_true_target: int = 1710
    split_proportions: dict[str, float] = field(
        default_factory=lambda: {"train": 0.556, "validation": 0.191, "test": 0.253}
    )
    group_by: str = "prop"

    _REQUIRED_COLUMNS: list[str] = field(
        default_factory=lambda: [
            "object_1",
            "object_2",
            "label",
            "prop",
            "subj_pop",
            "obj_pop",
        ]
    )

    _RENAME_MAP: dict[str, str] = field(
        default_factory=lambda: {
            "subj": "object_1",
            "obj": "object_2",
            "s_pop": "subj_pop",
            "o_pop": "obj_pop",
        },
        repr=False,
    )

    def _load_dataset(self) -> DatasetDict:
        # PopQA only publishes a "test" split.
        return load_dataset(self._normalize_name(self.config.hf_path))

    @cached_property
    def splits(self) -> list[str]:
        return list(self.split_proportions.keys())

    def _preprocess(self, split: str = "test") -> pd.DataFrame:
        df = self._full_df
        return df[df["split"] == split].drop(columns="split").reset_index(drop=True)

    # ------------------------------------------------------------------
    # Sampling pipeline (computed once, cached for the loader's lifetime)
    # ------------------------------------------------------------------

    @cached_property
    def _full_df(self) -> pd.DataFrame:
        ds = self._dataset["test"]  # pyright: ignore[reportIndexIssue]
        df = cast("pd.DataFrame", ds.to_pandas())  # pyright: ignore[reportCallIssue]
        df = df.rename(columns=self._RENAME_MAP)
        df = df.dropna(subset=["object_1", "object_2", "prop"])

        rng = np.random.default_rng(self.random_seed)

        true_df = self._sample_true_rows(df, rng)
        false_df = self._build_negatives(true_df, df, rng)

        full = pd.concat([true_df, false_df], ignore_index=True)
        full["split"] = self._assign_splits(full, rng)
        return full.sample(frac=1, random_state=self.random_seed).reset_index(drop=True)

    def _sample_true_rows(
        self, df: pd.DataFrame, rng: np.random.Generator
    ) -> pd.DataFrame:
        """Stratified sample of ~n_true_target True rows, proportional to each
        prop's frequency in the full dataset. The only pass over the full
        (unsampled) pool of rows."""
        n_total = len(df)
        parts = []
        for _, group in df.groupby("prop"):
            n = min(len(group), max(1, round(self.n_true_target * len(group) / n_total)))
            idx = rng.choice(group.index.to_numpy(), size=n, replace=False)
            parts.append(group.loc[idx])
        sampled = pd.concat(parts, ignore_index=True)
        sampled["label"] = "True"
        return sampled

    def _build_negatives(
        self,
        true_df: pd.DataFrame,
        full_df: pd.DataFrame,
        rng: np.random.Generator,
    ) -> pd.DataFrame:
        """One False row per True row: same subj/prop, `object_2` resampled
        from a different subj's obj within the same prop group, excluding
        the row's own obj value and any of its aliases/possible_answers."""
        sampled_pools = cast(
            "dict[str, list[str]]",
            true_df.groupby("prop")["object_2"].unique().apply(list).to_dict(),
        )
        full_pools: dict[str, list[str]] | None = None  # built lazily, only on fallback
        obj_pop_by_key = cast(
            "dict[tuple[str, str], float]",
            true_df.groupby(["prop", "object_2"])["obj_pop"].first().to_dict(),
        )

        rows = []
        n_fallback = 0
        n_skipped = 0
        for _, row in true_df.iterrows():
            prop = row["prop"]
            excluded = {row["object_2"]}
            excluded |= set(_parse_alias_list(row.get("o_aliases")))
            excluded |= set(_parse_alias_list(row.get("possible_answers")))

            candidates = [o for o in sampled_pools[prop] if o not in excluded]
            if not candidates:
                n_fallback += 1
                if full_pools is None:
                    full_pools = cast(
                        "dict[str, list[str]]",
                        full_df.groupby("prop")["object_2"]
                        .unique()
                        .apply(list)
                        .to_dict(),
                    )
                candidates = [o for o in full_pools.get(prop, []) if o not in excluded]
            if not candidates:
                n_skipped += 1
                continue

            distractor = candidates[rng.integers(len(candidates))]
            false_row = row.copy()
            false_row["object_2"] = distractor
            false_row["obj_pop"] = obj_pop_by_key.get((prop, distractor), row["obj_pop"])
            false_row["label"] = "False"
            rows.append(false_row)

        if n_fallback or n_skipped:
            log.debug(
                f"PopQA negative sampling: {n_fallback} rows fell back to the full "
                f"prop pool for a distractor, {n_skipped} rows had none available."
            )
        return pd.DataFrame(rows).reset_index(drop=True)

    def _assign_splits(
        self, full: pd.DataFrame, rng: np.random.Generator
    ) -> pd.Series:
        """Partition rows into train/validation/test, stratified by prop so
        every split keeps the full relation mix."""
        split_names = list(self.split_proportions.keys())
        proportions = list(self.split_proportions.values())
        assignments: dict[int, str] = {}
        for _, group in full.groupby("prop"):
            idx = group.index.to_numpy().copy()
            rng.shuffle(idx)
            n = len(idx)
            cuts = np.cumsum([round(p * n) for p in proportions[:-1]])
            for split_name, part_idx in zip(
                split_names, np.split(idx, cuts), strict=True
            ):
                for i in part_idx:
                    assignments[i] = split_name
        return full.index.to_series().map(assignments)
