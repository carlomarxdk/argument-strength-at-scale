from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from datasets import DatasetDict
    from omegaconf import DictConfig


@dataclass
class DataLoader:
    """Base class for dataset loading.
    Subclass and implement `_load_dataset`.
    Args:
        config: DictConfig with dataset specifications (see configs/experiment.yaml)
        sanity_check_samples: If >0, return only this many samples for quick testing
        random_seed: Random seed for reproducibility (if applicable)
    """

    config: DictConfig
    sanity_check_samples: int = 5
    random_seed: int = 42

    _REQUIRED_COLUMNS: list[str] = field(
        default_factory=lambda: ["object_1", "object_2", "label"]
    )

    def _load_dataset(self) -> DatasetDict:
        """Load raw dataset from HuggingFace. Override in subclass."""
        raise NotImplementedError

    @cached_property
    def _dataset(self) -> DatasetDict:
        """Load once, cache for the lifetime of the loader.
        Cached property ensures that the dataset is only loaded once, even if multiple splits are accessed.
        """
        return self._load_dataset()

    @cached_property
    def splits(self) -> list[str]:
        return list(self._dataset.keys())  # pyright: ignore

    def _preprocess(self, split: str) -> pd.DataFrame:
        """Preprocess a given split. Override in subclass to add custom logic."""
        ds = self._dataset
        return ds[split]  # pyright: ignore

    def _normalize_name(self, name: str) -> str:
        """Lowercase, strip whitespace, and remove trailing slash."""
        return name.rstrip("/").lower().strip()

    def processed(self, split: str, sanity_check: bool = False) -> pd.DataFrame:
        """Return processed dataset for a given split."""
        df = self._preprocess(split)
        if sanity_check:
            df = df.head(self.sanity_check_samples)
        return df[self._REQUIRED_COLUMNS]

    def object2_list(
        self, split: str | None = None, group_by: str | None = None
    ) -> list[str] | dict[str, list[str]]:
        """Unique object_2 values for a given split.

        Args:
            split: Restrict to one split, or pool across all splits if None.
            group_by: Optional column (e.g. "prop") to partition the pool by.
                Returns {group_value: [unique object_2, ...]}. Use this for
                multi-relation datasets so null/negative sampling stays within
                the same relation type.
        """
        if split is None:
            df = pd.concat(
                [self._preprocess(s) for s in self.splits], ignore_index=True
            )
        else:
            df = self._preprocess(split)
        if group_by is not None:
            return df.groupby(group_by)["object_2"].unique().apply(list).to_dict()
        return df["object_2"].unique().tolist()

    def object1_list(self, split: str | None = None) -> list[str]:
        """Unique object_1 values for a given split."""
        if split is None:
            df = pd.concat(
                [self._preprocess(s) for s in self.splits], ignore_index=True
            )
        else:
            df = self._preprocess(split)
        return df["object_1"].unique().tolist()

