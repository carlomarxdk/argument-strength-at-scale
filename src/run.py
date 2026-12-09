"""
Main entry point for collecting relevance scores (no PRIORS):
    1. Bayes Factor
    2. Risk Difference
Iterates over a dataset, collects Evidence per (condition, outcome) pair,
applies all configured metrics, and saves results to TSV.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import hydra
import polars as pl
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from experiment import ControlledExperiment
from metrics import (
    BayesFactor,
    NullAggregation,
    RelevanceMetric,
    RiskDifference,
)
from templates import ChatFormatter
from utils import get_device, hash_config
from utils_io import write_manifest

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizer

    from scores import Evidence


log = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Evidence -> flat dict for serialization
# ------------------------------------------------------------------


def evidence_to_record(
    evidence: Evidence,
    label: str,
    metrics: list[RelevanceMetric],
) -> dict:
    """
    Flatten an Evidence object into a dict suitable for a DataFrame row.
    Always saves raw scores so metrics can be recomputed offline.
    """
    record = {
        "condition": evidence.condition,
        "outcome": evidence.outcome,
        "stmt_id": evidence.stmt_id,
        "label": label,
        # Forward scores  PTP(Y|X)
        "forward_ptp": evidence.forward.ptp,
        "forward_log_prob": evidence.forward.log_prob,
        "forward_prob": evidence.forward.prob,
        "forward_num_tokens": evidence.forward.num_tokens,
        # Backward scores  PTP(X|Y)
        "backward_ptp": evidence.backward.ptp,
        "backward_log_prob": evidence.backward.log_prob,
        "backward_prob": evidence.backward.prob,
        "backward_num_tokens": evidence.backward.num_tokens,
        # Null distribution summaries
        "null_mean": evidence.null_distribution.mean,
        "null_gmean": evidence.null_distribution.gmean,
        "null_median": evidence.null_distribution.median,
        "null_std": evidence.null_distribution.std,
        "null_n_samples": len(evidence.null_distribution.samples),
        # Raw null PTPs, stored as a list string for later reloading
        "null_ptp_samples": str([s.ptp for s in evidence.null_distribution.samples]),
        "null_sampled_outcomes": str(evidence.null_distribution.sampled_outcomes),
    }

    # Computed metrics
    for metric in metrics:
        record[metric.name] = metric.compute(evidence)

    return record


# ------------------------------------------------------------------
# Config helpers
# ------------------------------------------------------------------


def _resolve_splits(cfg: DictConfig, dp) -> list[str]:
    if cfg.misc.sanity_check:
        return ["validation"] if cfg.dataset.name == "truthful_qa" else ["test"]
    if cfg.splits is None:
        return list(dp.splits)
    return list(cfg.splits)


def _validate_config(cfg: DictConfig) -> DictConfig:
    if cfg.device is None:
        OmegaConf.set_struct(cfg, False)
        cfg["device"] = str(get_device())
        OmegaConf.set_struct(cfg, True)
    return cfg


# ------------------------------------------------------------------
# Backend setup
# ------------------------------------------------------------------


def _build_runner(
    cfg: DictConfig,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    chat_formatter: ChatFormatter,
) -> ControlledExperiment:
    if cfg.backend == "hf":
        # Use the model's actual device rather than cfg.device: with a sharded
        # (multi-GPU) model, inputs must land on the first shard, which may
        # differ from the device computed before the model was loaded.
        return ControlledExperiment(
            model=model,
            tokenizer=tokenizer,
            device=str(model.device),  # type: ignore[union-attr]
            formatter=chat_formatter,
            batch_size=cfg.batch_size,
            seed=cfg.random_seed,
        )
    raise ValueError(f"Unknown backend: {cfg.backend!r}. Only 'hf' is supported")


def _build_model(
    cfg: DictConfig,
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    if cfg.backend == "hf":
        from utils import prepare_hf_model

        return prepare_hf_model(cfg)
    raise ValueError(f"Unknown backend: {cfg.backend!r}. Only 'hf' is supported")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------


@hydra.main(version_base=None, config_path="configs", config_name="exp")
def main(cfg: DictConfig) -> None:
    cfg = _validate_config(cfg)
    log.info(
        f"Model: {cfg.model.name} | Device: {cfg.device} | "
        f"Dataset: {cfg.dataset.name} | Batch size: {cfg.batch_size}"
    )

    # 1. Model
    model, tokenizer = _build_model(cfg)  # pyright: ignore[reportGeneralTypeIssues]

    # 2. Dataset
    dp = instantiate(cfg.dataset.processor)
    _ = dp.processed(split="train", sanity_check=cfg.misc.sanity_check)

    # 3. Templates: composed from StatementBuilder + PromptFormatter
    # Single-relation vs. multi-relation datasets, whose
    # `statements` config is a dict[group, StatementBuilder-config] (e.g. PopQA,
    # keyed by `prop`) with no top-level `_target_`. instantiate() only recurses
    # into nested `_target_`s when called on a parent that has one, so branch here.
    statements_node = cfg.dataset.statements
    if "_target_" in statements_node:
        statements = instantiate(statements_node)
    else:
        statements = {k: instantiate(v) for k, v in statements_node.items()}
    formatter = instantiate(cfg.formatter.formatter)  # e.g. JeopardyPromptFormatter
    chat_formatter = ChatFormatter(statements=statements, formatter=formatter)

    # 4. Metrics: define once, reuse across all splits
    metrics: list[RelevanceMetric] = [
        BayesFactor(NullAggregation.MEAN),
        BayesFactor(NullAggregation.GMEAN),
        BayesFactor(NullAggregation.MEDIAN),
        BayesFactor(NullAggregation.MAX),
        RiskDifference(NullAggregation.MEAN),
        RiskDifference(NullAggregation.GMEAN),
        RiskDifference(NullAggregation.MEDIAN),
        RiskDifference(NullAggregation.MAX),
    ]
    log.info(f"Metrics: {[m.name for m in metrics]}")

    # 5. Experiment runner
    runner = _build_runner(cfg, model, tokenizer, chat_formatter)

    group_by = cfg.dataset.get("group_by", None)
    runner.register(
        conditions=dp.object1_list(),
        outcomes=dp.object2_list(),
        outcome_pools=dp.object2_list(group_by=group_by) if group_by else None,
    )

    # 6. Run
    splits = _resolve_splits(cfg, dp)
    log.info(f"Splits: {splits}")

    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    for split in splits:
        _run_split(
            split=split,
            cfg=cfg,
            dp=dp,
            runner=runner,
            metrics=metrics,
        )

    log.info(f"Done. Results saved to {cfg.output_dir}")


def _run_split(
    split: str,
    cfg: DictConfig,
    dp,
    runner,
    metrics: list[RelevanceMetric],
) -> None:  # type: ignore[no-untyped-def]
    config_hash = hash_config(cfg)
    signature = f"{cfg.model.name}_{split}_{cfg.backend}_{config_hash}"
    log.info(f"Running split {split} with signature {signature}")

    checkpoint_path = Path(cfg.cache_dir) / f"checkpoint_{signature}.json.gz"
    out_path = Path(cfg.output_dir) / f"{signature}.tsv"

    if not cfg.misc.sanity_check:
        if out_path.exists():
            log.info(
                f"[{split}] Output file {out_path} already exists. Skipping split."
            )
            return
        log.info(f"[{split}] Output file {out_path} does not exist. Processing split.")

    _df = dp.processed(split=split, sanity_check=cfg.misc.sanity_check)

    if cfg.max_statements is not None:
        _df = _df.sample(n=cfg.max_statements, random_state=cfg.random_seed)

    num_null_samples = 5 if cfg.misc.sanity_check else cfg.num_samples

    log.info(f"[{split}] {len(_df)} statements | {num_null_samples} null samples each")

    pairs = [
        (row["object_1"], row["object_2"], row["label"]) for _, row in _df.iterrows()
    ]

    log.info(f"[{split}] {len(pairs)} pairs to process.")

    group_by = cfg.dataset.get("group_by", None)
    groups = _df[group_by].tolist() if group_by else None
    stmt_ids = _df["stmt_id"].tolist() if "stmt_id" in _df.columns else None

    runner.assemble(
        pairs, num_null_samples=num_null_samples, groups=groups, stmt_ids=stmt_ids
    )

    seq_log_path = Path(cfg.output_dir) / f"{signature}.sequences.jsonl"
    runner.write_sequence_log(seq_log_path)
    log.info(f"[{split}] Sequence log written to {seq_log_path}")

    scores = runner.run_inference(checkpoint_path=checkpoint_path)
    evidences = runner.reconstruct(scores)

    checkpoint_path.unlink(missing_ok=True)

    records = [
        evidence_to_record(evidence=evidence, label=m.label, metrics=metrics)
        for evidence, m in zip(evidences, runner.maps, strict=True)
    ]

    if cfg.misc.sanity_check:
        lf = pl.DataFrame(records)
        log.info(f"\n{lf.head()}")
        return

    lf = pl.DataFrame(records)
    lf.write_csv(out_path, separator="\t")
    log.info(f"[{split}] Saved {len(records)} records to {out_path}")

    write_manifest(
        tsv_path=Path(out_path),
        cfg=cfg,
        n_pairs=len(_df),
        split=split,
        n_null_samples=num_null_samples,
        cfg_hash=hash_config(cfg),
    )

    log.info(f"[{split}] Manifest written for {out_path.with_suffix('.manifest.json')}")


if __name__ == "__main__":
    main()
