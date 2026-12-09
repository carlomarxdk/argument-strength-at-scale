"""Tests for src/run.py, the main evidence-collection entry point.

Covers:
  - evidence_to_record: Evidence -> flat dict serialisation
  - _resolve_splits: split selection logic
  - _validate_config: device auto-detection fallback
  - _run_split end-to-end with a mocked runner (sanity-check mode)
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from metrics import (
    BayesFactor,
    NullAggregation,
    RiskDifference,
)
from run import (
    _resolve_splits,
    _run_split,
    _validate_config,
    evidence_to_record,
)
from scores import BaselineDistribution, ConditionalScores, Evidence

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _make_scores(
    prob=0.5,
    log_prob=-0.693,
    perplexity=2.0,
    ptp=0.5,
    num_tokens=3,
):
    return ConditionalScores(
        prob=prob,
        log_prob=log_prob,
        perplexity=perplexity,
        ptp=ptp,
        num_tokens=num_tokens,
    )


def _make_null(n=5, ptp=0.3):
    samples = [_make_scores(ptp=ptp, prob=ptp) for _ in range(n)]
    outcomes = [f"outcome_{i}" for i in range(n)]
    return BaselineDistribution(samples=samples, sampled_outcomes=outcomes)


def _make_evidence(
    condition="aspirin",
    outcome="headache",
    forward_ptp=0.6,
    backward_ptp=0.4,
    null_n=5,
    null_ptp=0.3,
):
    return Evidence(
        condition=condition,
        outcome=outcome,
        forward=_make_scores(ptp=forward_ptp, prob=forward_ptp),
        backward=_make_scores(ptp=backward_ptp, prob=backward_ptp),
        null_distribution=_make_null(n=null_n, ptp=null_ptp),
    )


# ------------------------------------------------------------------
# evidence_to_record
# ------------------------------------------------------------------


class TestEvidenceToRecord:
    def test_basic_fields_present(self):
        evidence = _make_evidence()
        metrics = [BayesFactor(NullAggregation.MEAN)]
        record = evidence_to_record(evidence, label="True", metrics=metrics)

        assert record["condition"] == "aspirin"
        assert record["outcome"] == "headache"
        assert record["label"] == "True"

    def test_forward_scores_populated(self):
        evidence = _make_evidence(forward_ptp=0.7)
        record = evidence_to_record(evidence, label="True", metrics=[])

        assert record["forward_ptp"] == pytest.approx(0.7)
        assert "forward_log_prob" in record
        assert "forward_prob" in record
        assert "forward_num_tokens" in record

    def test_backward_scores_populated(self):
        evidence = _make_evidence(backward_ptp=0.4)
        record = evidence_to_record(evidence, label="True", metrics=[])

        assert record["backward_ptp"] == pytest.approx(0.4)
        assert "backward_log_prob" in record
        assert "backward_prob" in record
        assert "backward_num_tokens" in record

    def test_null_distribution_fields(self):
        evidence = _make_evidence(null_n=7, null_ptp=0.25)
        record = evidence_to_record(evidence, label="True", metrics=[])

        assert record["null_n_samples"] == 7
        assert record["null_mean"] == pytest.approx(0.25)
        assert "null_gmean" in record
        assert "null_median" in record
        assert "null_std" in record
        assert "null_ptp_samples" in record
        assert "null_sampled_outcomes" in record

    def test_null_ptp_samples_is_string(self):
        evidence = _make_evidence(null_n=3)
        record = evidence_to_record(evidence, label="True", metrics=[])
        # Stored as string-encoded list
        assert isinstance(record["null_ptp_samples"], str)
        assert record["null_ptp_samples"].startswith("[")

    def test_metrics_included_in_record(self):
        evidence = _make_evidence(backward_ptp=0.5, null_ptp=0.3)
        metrics = [
            BayesFactor(NullAggregation.MEAN),
            RiskDifference(NullAggregation.MEAN),
        ]
        record = evidence_to_record(evidence, label="True", metrics=metrics)

        assert "bayes_factor_mean" in record
        assert "risk_diff_mean" in record
        assert np.isfinite(record["bayes_factor_mean"])
        assert np.isfinite(record["risk_diff_mean"])

    def test_all_aggregations_produce_keys(self):
        evidence = _make_evidence()
        metrics = [
            BayesFactor(NullAggregation.MEAN),
            BayesFactor(NullAggregation.GMEAN),
            BayesFactor(NullAggregation.MEDIAN),
            BayesFactor(NullAggregation.MAX),
            RiskDifference(NullAggregation.MEAN),
            RiskDifference(NullAggregation.GMEAN),
            RiskDifference(NullAggregation.MEDIAN),
            RiskDifference(NullAggregation.MAX),
        ]
        record = evidence_to_record(evidence, label="True", metrics=metrics)

        expected_keys = [
            "bayes_factor_mean",
            "bayes_factor_gmean",
            "bayes_factor_median",
            "bayes_factor_max",
            "risk_diff_mean",
            "risk_diff_gmean",
            "risk_diff_median",
            "risk_diff_max",
        ]
        for key in expected_keys:
            assert key in record, f"Missing key: {key}"

    def test_risk_difference_sign(self):
        """Risk diff should be positive when backward > null."""
        evidence = _make_evidence(backward_ptp=0.8, null_ptp=0.2)
        metrics = [RiskDifference(NullAggregation.MEAN)]
        record = evidence_to_record(evidence, label="True", metrics=metrics)
        assert record["risk_diff_mean"] > 0

    def test_risk_difference_negative_when_below_null(self):
        """Risk diff should be negative when backward < null."""
        evidence = _make_evidence(backward_ptp=0.1, null_ptp=0.5)
        metrics = [RiskDifference(NullAggregation.MEAN)]
        record = evidence_to_record(evidence, label="True", metrics=metrics)
        assert record["risk_diff_mean"] < 0

    def test_record_with_integer_label(self):
        evidence = _make_evidence()
        record = evidence_to_record(evidence, label="1", metrics=[])
        assert record["label"] == "1"


# ------------------------------------------------------------------
# _resolve_splits
# ------------------------------------------------------------------


class TestResolveSplits:
    def _make_cfg(
        self, sanity_check=False, dataset_name="med_indications", splits=None
    ):
        cfg = MagicMock()
        cfg.misc.sanity_check = sanity_check
        cfg.dataset.name = dataset_name
        cfg.splits = splits
        return cfg

    def _make_dp(self, splits_list):
        dp = MagicMock()
        dp.splits = splits_list
        return dp

    def test_sanity_check_med_returns_test(self):
        cfg = self._make_cfg(sanity_check=True, dataset_name="med_indications")
        dp = self._make_dp(["train", "test"])
        assert _resolve_splits(cfg, dp) == ["test"]

    def test_sanity_check_truthful_qa_returns_validation(self):
        cfg = self._make_cfg(sanity_check=True, dataset_name="truthful_qa")
        dp = self._make_dp(["train", "validation"])
        assert _resolve_splits(cfg, dp) == ["validation"]

    def test_no_sanity_no_splits_returns_all(self):
        cfg = self._make_cfg(sanity_check=False, splits=None)
        dp = self._make_dp(["train", "test", "validation"])
        result = _resolve_splits(cfg, dp)
        assert result == ["train", "test", "validation"]

    def test_explicit_splits(self):
        cfg = self._make_cfg(sanity_check=False, splits=["test"])
        dp = self._make_dp(["train", "test"])
        assert _resolve_splits(cfg, dp) == ["test"]


# ------------------------------------------------------------------
# _validate_config
# ------------------------------------------------------------------


class TestValidateConfig:
    @patch("run.get_device")
    def test_device_auto_detected_when_none(self, mock_get_device):
        mock_get_device.return_value = "cpu"
        cfg = MagicMock()
        cfg.device = None

        from omegaconf import OmegaConf

        cfg = OmegaConf.create({"device": None})

        result = _validate_config(cfg)
        assert result.device is not None
        assert isinstance(result.device, str)

    def test_device_preserved_when_set(self):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({"device": "cuda:0"})
        result = _validate_config(cfg)
        assert result.device == "cuda:0"


# ------------------------------------------------------------------
# _run_split end-to-end (sanity-check mode, mocked runner)
# ------------------------------------------------------------------


class TestRunSplit:
    """Test the _run_split pipeline with a mocked runner in sanity-check mode."""

    def _make_mock_runner(self, n_pairs):
        """Build a mock runner whose run_inference returns valid scores."""
        from experiment.base import EvidenceMap

        runner = MagicMock()
        num_null = 5
        maps = []
        total_scores = []

        idx = 0
        for i in range(n_pairs):
            fwd_idx = idx
            bwd_idx = idx + 1
            null_start = idx + 2
            null_end = idx + 2 + num_null
            maps.append(
                EvidenceMap(
                    condition=f"cond_{i}",
                    outcome=f"out_{i}",
                    label="True",
                    null_outcomes=[f"null_{j}" for j in range(num_null)],
                    forward_idx=fwd_idx,
                    backward_idx=bwd_idx,
                    null_start_idx=null_start,
                    null_end_idx=null_end,
                )
            )
            for _ in range(2 + num_null):
                total_scores.append(_make_scores())
            idx = null_end

        runner.maps = maps

        evidences = []
        for m in maps:
            evidences.append(
                Evidence(
                    condition=m.condition,
                    outcome=m.outcome,
                    forward=total_scores[m.forward_idx],
                    backward=total_scores[m.backward_idx],
                    null_distribution=BaselineDistribution(
                        samples=total_scores[m.null_start_idx : m.null_end_idx],
                        sampled_outcomes=m.null_outcomes,
                    ),
                )
            )

        runner.run_inference.return_value = total_scores
        runner.reconstruct.return_value = evidences
        return runner

    def _make_cfg(self, tmp_path, sanity_check=True):
        from omegaconf import OmegaConf

        return OmegaConf.create(
            {
                "model": {"name": "_test-model"},
                "dataset": {"name": "test_dataset"},
                "formatter": {"name": "jeopardy"},
                "backend": "hf",
                "device": "cpu",
                "version": "0.0.0",
                "output_dir": str(tmp_path / "output"),
                "cache_dir": str(tmp_path / "cache"),
                "num_samples": 50,
                "batch_size": 25,
                "random_seed": 42,
                "max_statements": None,
                "misc": {
                    "sanity_check": sanity_check,
                    "sc_num_samples": 5,
                    "sc_max_statements": 5,
                    "log_rate": 10,
                },
            }
        )

    def _make_dp(self, n_rows=3):
        """Return a mock data processor with n_rows rows."""
        import pandas as pd

        dp = MagicMock()
        df = pd.DataFrame(
            {
                "object_1": [f"cond_{i}" for i in range(n_rows)],
                "object_2": [f"out_{i}" for i in range(n_rows)],
                "label": ["True"] * n_rows,
            }
        )
        dp.processed.return_value = df
        return dp

    def test_sanity_check_runs_without_error(self, tmp_path):
        """End-to-end _run_split in sanity-check mode should not raise."""
        cfg = self._make_cfg(tmp_path, sanity_check=True)
        n_rows = 3
        dp = self._make_dp(n_rows)
        runner = self._make_mock_runner(n_rows)
        metrics = [
            BayesFactor(NullAggregation.MEAN),
            RiskDifference(NullAggregation.MEAN),
        ]

        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

        # Should not raise
        _run_split(split="test", cfg=cfg, dp=dp, runner=runner, metrics=metrics)

        runner.assemble.assert_called_once()
        runner.run_inference.assert_called_once()
        runner.reconstruct.assert_called_once()

    def test_non_sanity_writes_tsv(self, tmp_path):
        """In non-sanity mode, _run_split should write a TSV output file."""
        cfg = self._make_cfg(tmp_path, sanity_check=False)
        n_rows = 2
        dp = self._make_dp(n_rows)
        runner = self._make_mock_runner(n_rows)
        metrics = [BayesFactor(NullAggregation.MEAN)]

        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
        Path(cfg.cache_dir).mkdir(parents=True, exist_ok=True)

        _run_split(split="test", cfg=cfg, dp=dp, runner=runner, metrics=metrics)

        # Should have created a TSV file in the output dir
        tsv_files = list(Path(cfg.output_dir).glob("*.tsv"))
        assert len(tsv_files) >= 1

    def test_non_sanity_writes_manifest(self, tmp_path):
        """In non-sanity mode, _run_split should write a manifest JSON."""
        cfg = self._make_cfg(tmp_path, sanity_check=False)
        n_rows = 2
        dp = self._make_dp(n_rows)
        runner = self._make_mock_runner(n_rows)
        metrics = [BayesFactor(NullAggregation.MEAN)]

        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
        Path(cfg.cache_dir).mkdir(parents=True, exist_ok=True)

        _run_split(split="test", cfg=cfg, dp=dp, runner=runner, metrics=metrics)

        manifest_files = list(Path(cfg.output_dir).glob("*.manifest.json"))
        assert len(manifest_files) >= 1

    def test_skip_existing_output(self, tmp_path):
        """If output TSV already exists in non-sanity mode, split should be skipped."""
        cfg = self._make_cfg(tmp_path, sanity_check=False)
        dp = self._make_dp(2)
        runner = self._make_mock_runner(2)
        metrics = [BayesFactor(NullAggregation.MEAN)]

        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
        Path(cfg.cache_dir).mkdir(parents=True, exist_ok=True)

        # Run once to create the output file
        _run_split(split="test", cfg=cfg, dp=dp, runner=runner, metrics=metrics)

        # Reset call count
        runner.run_inference.reset_mock()

        # Run again: should skip
        _run_split(split="test", cfg=cfg, dp=dp, runner=runner, metrics=metrics)
        runner.run_inference.assert_not_called()

    def test_tsv_has_correct_columns(self, tmp_path):
        """The output TSV should contain the expected columns."""
        import polars as pl

        cfg = self._make_cfg(tmp_path, sanity_check=False)
        n_rows = 2
        dp = self._make_dp(n_rows)
        runner = self._make_mock_runner(n_rows)
        metrics = [
            BayesFactor(NullAggregation.MEAN),
            RiskDifference(NullAggregation.MEAN),
        ]

        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
        Path(cfg.cache_dir).mkdir(parents=True, exist_ok=True)

        _run_split(split="test", cfg=cfg, dp=dp, runner=runner, metrics=metrics)

        tsv_files = list(Path(cfg.output_dir).glob("*.tsv"))
        assert len(tsv_files) >= 1

        df = pl.read_csv(tsv_files[0], separator="\t")
        expected_cols = {
            "condition",
            "outcome",
            "label",
            "forward_ptp",
            "backward_ptp",
            "null_mean",
            "null_n_samples",
            "bayes_factor_mean",
            "risk_diff_mean",
        }
        assert expected_cols.issubset(set(df.columns))
        assert len(df) == n_rows

    def test_num_null_samples_in_sanity_mode(self, tmp_path):
        """In sanity mode, num_null_samples should be 5."""
        cfg = self._make_cfg(tmp_path, sanity_check=True)
        dp = self._make_dp(2)
        runner = self._make_mock_runner(2)
        metrics = []

        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

        _run_split(split="test", cfg=cfg, dp=dp, runner=runner, metrics=metrics)

        call_args = runner.assemble.call_args
        assert (
            call_args.kwargs.get("num_null_samples") == 5
            or call_args[1].get("num_null_samples") == 5
        )
