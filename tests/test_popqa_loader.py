"""Tests for src/dataloader/popqa_loader.py.

Covers:
  - _parse_alias_list: JSON alias/possible_answers parsing
  - _sample_true_rows: stratified sampling proportional to prop frequency
  - _build_negatives: same-prop distractor sampling, alias exclusion,
    never crossing prop groups
  - _assign_splits: stratified train/validation/test partitioning
  - full pipeline (splits, object2_list(group_by=...), no True/False leakage)
    against a stubbed (no-network) HF dataset
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dataloader.popqa_loader import PopQALoader, _parse_alias_list

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _loader(**kwargs) -> PopQALoader:
    cfg = OmegaConf.create({"hf_path": "akariasai/popqa"})
    return PopQALoader(config=cfg, random_seed=42, **kwargs)


def _raw_row(
    subj: str,
    prop: str,
    obj: str,
    o_aliases: list[str] | None = None,
    possible_answers: list[str] | None = None,
    s_pop: int = 1,
    o_pop: int = 1,
) -> dict:
    return {
        "object_1": subj,
        "prop": prop,
        "object_2": obj,
        "o_aliases": json.dumps(o_aliases or []),
        "possible_answers": json.dumps(possible_answers if possible_answers is not None else [obj]),
        "subj_pop": s_pop,
        "obj_pop": o_pop,
    }


# ------------------------------------------------------------------
# _parse_alias_list
# ------------------------------------------------------------------


class TestParseAliasList:
    def test_parses_json_list(self):
        assert _parse_alias_list('["a", "b"]') == ["a", "b"]

    def test_none_or_empty_string(self):
        assert _parse_alias_list(None) == []
        assert _parse_alias_list("") == []

    def test_non_list_json(self):
        assert _parse_alias_list('{"a": 1}') == []

    def test_already_a_list(self):
        assert _parse_alias_list(["x", "y"]) == ["x", "y"]

    def test_malformed_json(self):
        assert _parse_alias_list("not json") == []


# ------------------------------------------------------------------
# _sample_true_rows
# ------------------------------------------------------------------


class TestSampleTrueRows:
    def test_proportional_to_prop_frequency(self):
        rows = [_raw_row(f"s{i}", "occupation", f"o{i}") for i in range(80)] + [
            _raw_row(f"t{i}", "color", f"c{i}") for i in range(20)
        ]
        df = pd.DataFrame(rows)
        loader = _loader(n_true_target=20)
        rng = np.random.default_rng(0)

        sampled = loader._sample_true_rows(df, rng)
        counts = sampled["prop"].value_counts()

        assert counts["occupation"] == 16  # 80/100 * 20
        assert counts["color"] == 4  # 20/100 * 20
        assert (sampled["label"] == "True").all()


# ------------------------------------------------------------------
# _build_negatives
# ------------------------------------------------------------------


class TestBuildNegatives:
    def test_one_false_row_per_true_row_same_prop(self):
        rows = [_raw_row(f"s{i}", "occupation", f"o{i}") for i in range(5)]
        true_df = pd.DataFrame(rows)
        true_df["label"] = "True"
        loader = _loader()
        rng = np.random.default_rng(0)

        false_df = loader._build_negatives(true_df, true_df, rng).reset_index(drop=True)

        assert len(false_df) == len(true_df)
        assert (false_df["label"] == "False").all()
        assert (false_df["prop"] == "occupation").all()
        for i in range(len(false_df)):
            assert false_df.loc[i, "object_2"] != true_df.loc[i, "object_2"]

    def test_never_crosses_prop_groups(self):
        rows = [_raw_row(f"s{i}", "occupation", f"o{i}") for i in range(5)] + [
            _raw_row(f"t{i}", "color", f"c{i}") for i in range(5)
        ]
        true_df = pd.DataFrame(rows)
        true_df["label"] = "True"
        loader = _loader()
        rng = np.random.default_rng(0)

        false_df = loader._build_negatives(true_df, true_df, rng)

        for _, row in false_df.iterrows():
            expected_prefix = "o" if row["prop"] == "occupation" else "c"
            assert row["object_2"].startswith(expected_prefix)

    def test_excludes_own_answer_and_its_aliases(self):
        # s0's only same-prop peer answers "political leader", which is an
        # alias of s0's own true answer "politician", so no valid distractor
        # exists anywhere in the pool, so s0 must be skipped entirely.
        true_df = pd.DataFrame(
            [
                _raw_row(
                    "s0",
                    "occupation",
                    "politician",
                    o_aliases=["political leader"],
                ),
                _raw_row("s1", "occupation", "political leader"),
            ]
        )
        true_df["label"] = "True"
        loader = _loader()
        rng = np.random.default_rng(0)

        false_df = loader._build_negatives(true_df, true_df, rng)

        assert "s0" not in false_df["object_1"].to_numpy()


# ------------------------------------------------------------------
# _assign_splits
# ------------------------------------------------------------------


class TestAssignSplits:
    def test_stratified_and_covers_all_rows(self):
        rows = [_raw_row(f"s{i}", "occupation", f"o{i}") for i in range(100)]
        df = pd.DataFrame(rows)
        df["label"] = "True"
        loader = _loader(
            split_proportions={"train": 0.6, "validation": 0.2, "test": 0.2}
        )
        rng = np.random.default_rng(0)

        result = loader._assign_splits(df, rng)

        assert result.isna().sum() == 0
        counts = result.value_counts()
        assert counts["train"] == 60
        assert counts["validation"] == 20
        assert counts["test"] == 20

    def test_every_prop_present_in_every_split(self):
        rows = [_raw_row(f"s{i}", "occupation", f"o{i}") for i in range(50)] + [
            _raw_row(f"t{i}", "color", f"c{i}") for i in range(50)
        ]
        df = pd.DataFrame(rows)
        df["label"] = "True"
        loader = _loader()
        rng = np.random.default_rng(0)

        df = df.assign(split=loader._assign_splits(df, rng))

        for split in loader.splits:
            props_in_split = set(df.loc[df["split"] == split, "prop"])
            assert props_in_split == {"occupation", "color"}


# ------------------------------------------------------------------
# Full pipeline (no network; stubbed HF dataset)
# ------------------------------------------------------------------


def _fake_dataset_dict(rows: list[dict]) -> DatasetDict:
    return DatasetDict({"test": Dataset.from_pandas(pd.DataFrame(rows))})


class TestFullPipeline:
    def _stubbed_loader(self, monkeypatch, n_per_prop: int = 40, n_true_target: int = 30):
        props = ["occupation", "capital", "color"]
        rows = [
            _raw_row(f"{prop}_s{i}", prop, f"{prop}_o{i}")
            for prop in props
            for i in range(n_per_prop)
        ]
        loader = _loader(n_true_target=n_true_target)
        monkeypatch.setattr(loader, "_load_dataset", lambda: _fake_dataset_dict(rows))
        return loader, props

    def test_splits_are_synthetic_train_validation_test(self, monkeypatch):
        loader, _ = self._stubbed_loader(monkeypatch)
        assert loader.splits == ["train", "validation", "test"]

    def test_no_true_false_leakage_and_stays_in_group(self, monkeypatch):
        loader, props = self._stubbed_loader(monkeypatch)
        full = loader._full_df

        assert set(full["label"].unique()) == {"True", "False"}
        pools = loader.object2_list(group_by="prop")
        assert set(pools.keys()) == set(props)

        false_rows = full[full["label"] == "False"]
        true_by_subj_prop = (
            full[full["label"] == "True"]
            .groupby(["object_1", "prop"])["object_2"]
            .apply(set)
        )
        for _, row in false_rows.iterrows():
            # distractor stays within the same prop's pool
            assert row["object_2"] in pools[row["prop"]]
            # distractor never equals this subj's own true answer
            assert row["object_2"] not in true_by_subj_prop.get(
                (row["object_1"], row["prop"]), set()
            )

    def test_object1_list_restored(self, monkeypatch):
        loader, _ = self._stubbed_loader(monkeypatch)
        assert len(loader.object1_list()) > 0
        assert len(loader.object1_list(split="train")) > 0
