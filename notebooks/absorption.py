"""Absorption analysis: does the conditional score P(Y|X) absorb what the
relevance score R(Y,X) carries as the LLM grows?

Three per-model quantities, each read against model size:

- LOCO increment `d` = AP_PR - AP_P (and Rel-AP), from
  `performance_eval.loco_ap_by_model`: does R still pay *alongside* P?
- Spearman's rho between the two scores (`rank_agreement_by_model`,
  `spearman_ci_by_model`): do the two scores rank the statements alike?
- Commonality decomposition of pseudo-R^2, from `commonality.py`: how much of
  what R explains is shared with P, and how much is unique to it?

This module holds the rank-agreement estimators and the helpers that report a
size trend (`trend_kind`, `trend_ci`, `fmt_p`); LOCO and commonality are reused
from their own modules.
"""

from __future__ import annotations

import zlib

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from scipy.stats import t as t_dist

try:
    from notebooks.utils import MODELS, MODELS_META, N_BOOT, family_of, with_lang_size
except ImportError:  # run from inside notebooks/
    from utils import MODELS, MODELS_META, N_BOOT, family_of, with_lang_size


# ── rank agreement ──────────────────────────────────────────────────────────

def rank_agreement_by_model(df_all: pl.DataFrame, metric_a: str, metric_b: str,
                            models: list[str] = MODELS) -> pl.DataFrame:
    """Per-model Spearman rank correlation between `metric_a` and `metric_b`.

    Rho climbing towards 1 as size grows is the direct signature of the
    conditional score increasingly agreeing with the relevance score, i.e. of
    the relevance score adding less that is new. Distance correlation is
    reported beside it: it measures dependence on the values rather than the
    ranks, so the two together show whether agreement is only monotone.

    Args:
        df_all: Rows with `model_name` and both metrics.
        metric_a, metric_b: Columns to correlate. Non-finite pairs are dropped.
        models: Model names to include, in output order.

    Returns:
        One row per model with `spearman`, `spearman_p`, `distance_corr`,
        `n_params`, `log_n_params` and `family`.
    """
    import dcor

    rows = []
    for model in models:
        group = df_all.filter(pl.col("model_name") == model)
        if group.is_empty():
            continue
        a = group[metric_a].to_numpy()
        b = group[metric_b].to_numpy()
        valid = np.isfinite(a) & np.isfinite(b)
        rho, p = spearmanr(a[valid], b[valid])
        rows.append({
            "model": model, "spearman": float(rho), "spearman_p": float(p),
            "distance_corr": float(dcor.distance_correlation(a[valid], b[valid])),
            "n_params": MODELS_META[model][1], "family": family_of(model),
        })
    return pl.DataFrame(rows).pipe(with_lang_size)


def spearman_ci_by_model(df: pl.DataFrame, col_a: str, col_b: str,
                         cluster_col: str = "set_id", n_boot: int = N_BOOT,
                         seed: int = 0, alpha: float = 0.05,
                         models: list[str] = MODELS) -> pl.DataFrame:
    """Per-model Spearman rho with a cluster-bootstrap percentile interval.

    The resampling unit is the item cluster, not the row: statements sharing a
    question/answer set are not independent, so resampling rows would give an
    interval that is too narrow. Seeding matches
    `commonality.bootstrap_ci_by_model` (`[seed, crc32(model)]`), so adding or
    dropping a model leaves every other model's draws untouched.

    Args:
        df: Rows with `model_name`, both columns and `cluster_col`.
        col_a, col_b: Columns to correlate. Non-finite pairs are dropped.
        cluster_col: Column grouping dependent rows.
        n_boot: Bootstrap resamples.
        seed: Base seed, combined with the model name.
        alpha: Two-sided level for the percentile interval.
        models: Model names to include, in output order.

    Returns:
        One row per model with `spearman`, `spearman_lo`, `spearman_hi`,
        `spearman_se` (standard deviation of the draws, the sampling SE a
        meta-regression of rho needs) and `n_boot_valid`, the draws with a
        defined rho.
    """
    rows = []
    for model in models:
        g = df.filter(pl.col("model_name") == model)
        if g.is_empty():
            continue
        a, b = g[col_a].to_numpy(), g[col_b].to_numpy()
        clusters = g[cluster_col].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        a, b, clusters = a[ok], b[ok], clusters[ok]

        # row indices grouped by cluster, so a replicate is a concatenation of
        # whole clusters rather than a row sample
        _, inverse = np.unique(clusters, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        starts = np.searchsorted(inverse[order], np.arange(inverse.max() + 2))
        by_cluster = [order[starts[k]:starts[k + 1]] for k in range(inverse.max() + 1)]

        rng = np.random.default_rng([seed, zlib.crc32(model.encode())])
        draws = np.empty(n_boot)
        for i in range(n_boot):
            pick = rng.integers(0, len(by_cluster), len(by_cluster))
            idx = np.concatenate([by_cluster[j] for j in pick])
            draws[i] = spearmanr(a[idx], b[idx])[0]

        rows.append({
            "model": model,
            "spearman": float(spearmanr(a, b)[0]),
            "spearman_se": float(np.nanstd(draws, ddof=1)),
            "spearman_lo": float(np.nanpercentile(draws, 100 * alpha / 2)),
            "spearman_hi": float(np.nanpercentile(draws, 100 * (1 - alpha / 2))),
            "n_boot_valid": int(np.isfinite(draws).sum()),
        })
    return pl.DataFrame(rows)


# ── reporting a size trend ──────────────────────────────────────────────────

def trend_kind(trend: dict) -> str:
    """Which estimator produced this fit, `"meta"` or `"ols"`.

    `fit_trend` tags its result with `kind`, but a trend that comes straight
    from `r_utils.fit_meta` is untagged. `tau2` identifies it: only the meta
    branch estimates a between-model variance.
    """
    return trend.get("kind") or ("meta" if trend.get("tau2") is not None else "ols")


def trend_ci(trend: dict, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided CI on the slope, from whichever fit produced it.

    `metafor` returns its own interval (Knapp-Hartung, already on a t reference
    with its own dof); the unweighted fit returns only `se` and `dof`, so its
    interval is built here on the matching t quantile. One 1.96 for both would
    widen the meta rows and narrow the OLS ones.
    """
    if trend.get("ci_lo") is not None:
        return float(trend["ci_lo"]), float(trend["ci_hi"])
    half = t_dist.ppf(1 - alpha / 2, trend["dof"]) * trend["se"]
    return trend["slope"] - half, trend["slope"] + half


def fmt_p(p: float) -> str:
    r"""`$0.158$`, or `$1.5 \times 10^{-7}$` once the decimal form is unreadable.
    Never rounded to `0.000`, which reads as exactly zero."""
    if p >= 1e-3:
        return f"${p:.3f}$"
    mantissa, exponent = f"{p:.1e}".split("e")
    return rf"${mantissa} \times 10^{{{int(exponent)}}}$"
