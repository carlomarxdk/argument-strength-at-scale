"""How much of what one score explains is already explained by another.

Two scores (`metric_a`, `metric_b`) are used to predict the same binary label.
This module answers "how much of `metric_b`'s explanatory power is *new*, given
that we already have `metric_a`?" and, across models, how that answer changes
with model size. It reports the answer in two equivalent parametrisations:

**Commonality analysis** (Chevan & Sutherland, 1991). Fit three logistic
regressions (`label ~ a`, `label ~ b`, `label ~ a + b`), take each one's
Efron pseudo-R^2 (the squared-error R^2 of its predicted probabilities), and
split the joint fit into overlapping and exclusive parts::

    common    = R2_a + R2_b - R2_ab      # explained by either score alone
    unique_a  = R2_ab - R2_b             # a's contribution net of b
    unique_b  = R2_ab - R2_a             # b's contribution net of a

    shared_fraction_b = common / R2_b    # of b's power, the share a already has
    shared_fraction_a = common / R2_a

**LMG / Shapley decomposition** (Lindeman, Merenda & Gold, 1980; the `lmg`
metric in `relaimpo`). A predictor's importance is the increment it adds to
R^2, averaged over every order in which the predictors could enter the model.
With two predictors there are exactly two orders: `b` entering first
contributes `R2_b`, and `b` entering second contributes `unique_b`. So::

    lmg_b       = 0.5 * R2_b + 0.5 * unique_b   ( = unique_b + 0.5 * common )
    lmg_share_b = lmg_b / R2_ab                 # b's share of the joint fit

By construction `lmg_a + lmg_b == R2_ab` exactly, so `lmg_share_a +
lmg_share_b == 1`. At two predictors LMG is therefore *not* a second,
independent analysis: it is the same three pseudo-R^2 values rearranged. Which
one to report depends on the question. `shared_fraction_b` answers "how much of
b is redundant with a"; `lmg_share_b` answers "of everything the pair explains,
how much is attributable to b". The two can move in opposite directions, and
both can rise while the total `R2_ab` also rises; nothing forces a trade-off.

One property of LMG is worth stating before it surprises a reader: it splits
`common` evenly between the two predictors, whichever one "deserves" it. In the
synthetic check at the bottom of this file, `b` is 99.9% redundant with `a`
(`shared_fraction_b = 0.999`) and yet still receives 45% of the joint fit
(`lmg_share_b = 0.449`). So LMG shares are a statement about attribution under
an even split, not about redundancy; for redundancy read `shared_fraction_b`
and `unique_b`.

Held out by default
-------------------
Two correlated predictors can manufacture a shared/unique split when R^2 is
computed on the same rows the coefficients were fit on. So the percentile
transform of each score and all three logistic fits are taken from `df_train`
only, and every R^2 is evaluated on `df_holdout`::

    R2_x = 1 - sum_holdout (y - p_x)^2 / sum_holdout (y - mean_holdout(y))^2

with `p_x` the fit's predicted probability. The baseline is the holdout's own
label mean, so R2_x is the fraction by which the fit lowers the holdout Brier
score relative to a constant prediction.

Passing `df_holdout=None` gives the in-sample version instead (fit and evaluate
on the same rows), which is worth reporting only as a comparison.

Caveats a reader should know
----------------------------
1. Efron's R^2 is the OLS R^2 formula applied to predicted probabilities: a
   share of the label's squared error (Brier score) that the fit removes, not
   of explained deviance (that would be McFadden's likelihood-ratio R^2). The
   commonality and LMG algebra carries over unchanged; the phrase "variance
   explained" holds only in that squared-error sense.
2. Out-of-sample pseudo-R^2 can be negative, and `common` can be negative
   (classical suppression). Where that happens the word "share" stops being
   meaningful and `shared_fraction_*` must not be read as a proportion. LMG's
   familiar non-negativity guarantee is an in-sample property, so check the
   signs rather than assuming them.
3. `bootstrap_ci_by_model` resamples the *holdout* by item cluster with the
   train fit held fixed. Its SEs are therefore conditional on that fit: they
   capture holdout sampling error, not uncertainty in the coefficients.
4. In this project `metric_a` is `forward_ptp` (the raw conditional score,
   `P(Y|X)`) and `metric_b` is `bayes_factor_mean` (the null-corrected
   relevance score). Every `*_b` column is about the relevance score.

Output columns
--------------
`r2_a`, `r2_b`, `r2_ab`   the three pseudo-R^2 values everything is built from
`common`                  overlap of the two scores' explanatory power
`unique_a`, `unique_b`    each score's contribution net of the other
`lmg_a`, `lmg_b`          LMG/Shapley importance; the two sum to `r2_ab`
`lmg_share_a/_b`          the same as a fraction of `r2_ab`; the two sum to 1
`shared_fraction_a/_b`    `common / R2_x`: the redundant share of that score

plus `model`, `family`, `n_params`, `log_n_params`, `n_train`, `n_holdout`, and
from the bootstrap `<column>_se`, `<column>_lo`, `<column>_hi`, `n_boot_valid`.

Run `python commonality.py` to check the decomposition identities on synthetic
data.
"""

from __future__ import annotations

import warnings
import zlib
from typing import Callable

import numpy as np
import polars as pl
from sklearn.metrics import r2_score


try:                                 # repo root on sys.path, as the notebooks set up
    from notebooks.clean_lib import fit_logistic_irls, fit_percentile_transform, with_lang_size
except ImportError:                  # notebooks/ itself on sys.path
    from clean_lib import fit_logistic_irls, fit_percentile_transform, with_lang_size

#: Every quantity the decomposition produces, in the order it is reported.
DECOMPOSITION_COLUMNS = [
    "r2_a", "r2_b", "r2_ab", "common", "unique_a", "unique_b",
    "shared_fraction_a", "shared_fraction_b",
    "lmg_a", "lmg_b", "lmg_share_a", "lmg_share_b",
]

# Version tag for the columns `bootstrap_ci_by_model` returns, used as the
# `"columns"` entry of its cache key. `cache_frame` keys on inputs, not code, so
# bump this whenever `DECOMPOSITION_COLUMNS` changes; every notebook caching
# "commonality_lmg" reads it from here, so they cannot rebuild over each other.
COMMONALITY_COLUMNS = "lmg+shared_fraction"


def efron_pseudo_r2(a_train, b_train, y_train,
                    a_holdout, b_holdout, y_holdout) -> dict[str, float]:
    """The three pseudo-R^2 values the decomposition is built from.

    Fits `label ~ a`, `label ~ b` and `label ~ a + b` on the train arrays and
    scores each fit on the holdout arrays by Efron's pseudo-R^2,
    `1 - sum (y - p)^2 / sum (y - mean(y))^2`, with `p` the fit's predicted
    probability and the mean taken over the holdout labels. Pass the train
    arrays twice for the in-sample version.

    Args:
        a_train: `metric_a` scores for the rows the fits use.
        b_train: `metric_b` scores for the rows the fits use.
        y_train: Binary labels (0.0/1.0) for those rows.
        a_holdout: `metric_a` scores for the rows the fits are scored on.
        b_holdout: `metric_b` scores for those rows.
        y_holdout: Binary labels for those rows.

    Returns:
        Dict with keys `r2_a`, `r2_b` and `r2_ab`, ready for
        `decompose_r2(**result)`. All three are `nan` when the train labels
        hold one class only, since the logistic fits are then undefined.

    Notes:
        Held-out pseudo-R^2 is not bounded below by zero: a fit that
        generalises worse than predicting the holdout label mean scores
        negative, which is informative rather than a defect.
    """
    a_train = np.asarray(a_train, float); b_train = np.asarray(b_train, float)
    a_holdout = np.asarray(a_holdout, float); b_holdout = np.asarray(b_holdout, float)
    y_train = np.asarray(y_train, float); y_holdout = np.asarray(y_holdout, float)

    if y_train.min() == y_train.max():   # one class: nothing for a logistic fit to separate
        return {"r2_a": np.nan, "r2_b": np.nan, "r2_ab": np.nan}

    def pseudo_r2(X_train: np.ndarray, X_holdout: np.ndarray) -> float:
        beta, _ = fit_logistic_irls(X_train, y_train)
        preds = 1.0 / (1.0 + np.exp(-(np.column_stack([np.ones(len(y_holdout)), X_holdout]) @ beta)))
        return r2_score(y_holdout, preds, force_finite=True)

    return {
        "r2_a": pseudo_r2(a_train[:, None], a_holdout[:, None]),
        "r2_b": pseudo_r2(b_train[:, None], b_holdout[:, None]),
        "r2_ab": pseudo_r2(np.column_stack([a_train, b_train]),
                           np.column_stack([a_holdout, b_holdout])),
    }


def decompose_r2(r2_a: float, r2_b: float, r2_ab: float) -> dict[str, float]:
    """Commonality and LMG/Shapley decomposition of two predictors' R^2.

    Pure arithmetic on the three pseudo-R^2 values, with no fitting, so the same
    function serves the point estimate and every bootstrap replicate. See the
    module docstring for what each quantity means.

    Args:
        r2_a: Pseudo-R^2 of `metric_a` alone.
        r2_b: Pseudo-R^2 of `metric_b` alone.
        r2_ab: Pseudo-R^2 of both scores together.

    Returns:
        Dict keyed by `DECOMPOSITION_COLUMNS`. `lmg_a + lmg_b == r2_ab` and
        `lmg_share_a + lmg_share_b == 1` hold by construction. The
        `shared_fraction_*` and `lmg_share_*` entries are `nan` when their
        denominator is not positive, since a ratio to a non-positive R^2 is not
        a share of anything.
    """
    common = r2_a + r2_b - r2_ab
    unique_a = r2_ab - r2_b
    unique_b = r2_ab - r2_a
    lmg_a = 0.5 * r2_a + 0.5 * unique_a      # average over the two entry orders
    lmg_b = 0.5 * r2_b + 0.5 * unique_b
    return {
        "r2_a": r2_a, "r2_b": r2_b, "r2_ab": r2_ab,
        "common": common, "unique_a": unique_a, "unique_b": unique_b,
        # Of each score's own explanatory power, the share the other already
        # has: common / R2_b = C / (C + U_b), since C + U_b = R2_b.
        "shared_fraction_a": common / r2_a if r2_a > 0 else np.nan,
        "shared_fraction_b": common / r2_b if r2_b > 0 else np.nan,
        "lmg_a": lmg_a, "lmg_b": lmg_b,
        "lmg_share_a": lmg_a / r2_ab if r2_ab > 0 else np.nan,
        "lmg_share_b": lmg_b / r2_ab if r2_ab > 0 else np.nan,
    }


def _percentile_scores(train: pl.DataFrame, holdout: pl.DataFrame,
                       metric_a: str, metric_b: str) -> tuple[np.ndarray, ...]:
    """Put both scores on a common percentile scale and binarise the label.

    The percentile mapping is fit on the train rows and applied unchanged to
    the holdout, so the holdout's own distribution never informs its scores
    (the rank-based analogue of fitting a scaler on train). Percentiles also
    make the two metrics (a probability and a Bayes factor, on very different
    scales) comparable as logistic predictors.

    Args:
        train: Rows for one model, used to fit the mapping and the models.
        holdout: Rows to be scored (pass `train` again for the in-sample case).
        metric_a: Column name of the first score.
        metric_b: Column name of the second score.

    Returns:
        `(a_train, b_train, y_train, a_holdout, b_holdout, y_holdout)`, with
        labels coded 1.0 for `"True"` and 0.0 otherwise.
    """
    to_percentile_a = fit_percentile_transform(train[metric_a].to_numpy())
    to_percentile_b = fit_percentile_transform(train[metric_b].to_numpy())
    return (
        to_percentile_a(train[metric_a].to_numpy()),
        to_percentile_b(train[metric_b].to_numpy()),
        (train["label"] == "True").to_numpy().astype(float),
        to_percentile_a(holdout[metric_a].to_numpy()),
        to_percentile_b(holdout[metric_b].to_numpy()),
        (holdout["label"] == "True").to_numpy().astype(float),
    )


def bootstrap_ci_by_model(df_train: pl.DataFrame, metric_a: str, metric_b: str,
                          df_holdout: pl.DataFrame | None,
                          models: list[str], models_meta: dict[str, tuple],
                          family_of: Callable[[str], str],
                          cluster_col: str = "set_id", n_boot: int = 1000,
                          seed: int = 0, alpha: float = 0.05) -> pl.DataFrame:
    """Per-model point estimates with cluster-bootstrap SEs and percentile CIs.

    The resampling unit is the *item cluster*, not the row: several rows share
    one question/answer set and are not independent, so resampling rows would
    understate the uncertainty. The train fit is held fixed and only the
    holdout is resampled, which makes these intervals conditional on that fit
    (caveat 3 in the module docstring). Each model is seeded from its own name,
    so adding or dropping models leaves the others' draws untouched.

    Args:
        df_train: Rows the fits use.
        metric_a: Column name of the reference score.
        metric_b: Column name of the score under test.
        df_holdout: Rows to evaluate and resample, or `None` for in-sample.
        models: Model names to include.
        models_meta: Maps model name to `(display_label, n_params_in_billions)`.
        family_of: Maps a model name to its family.
        cluster_col: Column identifying the resampling unit, on the frame being
            resampled. A holdout frame usually needs it added first:
            `clean_lib.add_cluster_id(df_holdout, on=["prop", "outcome"],
            alias="set_id")`.
        n_boot: Number of bootstrap replicates.
        seed: Base seed, combined with each model's name.
        alpha: Two-sided level, so `0.05` gives a 95% interval.

    Returns:
        One row per model with, for every entry of `DECOMPOSITION_COLUMNS`, the
        point estimate plus `<column>_se`, `<column>_lo`, `<column>_hi`, and
        `n_boot_valid` (replicates that produced a usable fit). The `_se`
        columns are what `r_utils.fit_meta` needs for a random-effects
        meta-regression against `log_n_params`.

    Raises:
        ValueError: If `cluster_col` is missing from the frame being resampled.

    Warns:
        UserWarning: If `df_holdout is None`, because resampling the very rows
            the fixed fit was estimated on does not give a meaningful SE.
    """
    if df_holdout is None:
        warnings.warn("df_holdout=None resamples the rows the fit was estimated on; "
                      "the resulting SEs understate uncertainty. Pass a holdout "
                      "frame for intervals that mean something.", stacklevel=2)
    resampled = df_train if df_holdout is None else df_holdout
    if cluster_col not in resampled.columns:
        raise ValueError(
            f"{cluster_col!r} is not a column of the frame being resampled. Add it "
            f"first, e.g. add_cluster_id(df_holdout, on=['prop', 'outcome'], "
            f"alias={cluster_col!r})."
        )

    rows = []
    for model in models:
        train = df_train.filter(pl.col("model_name") == model)
        holdout = train if df_holdout is None else df_holdout.filter(pl.col("model_name") == model)
        if train.is_empty() or holdout.is_empty():
            continue

        scores = _percentile_scores(train, holdout, metric_a, metric_b)
        point = decompose_r2(**efron_pseudo_r2(*scores))
        replicates = _bootstrap_holdout(
            *scores, holdout[cluster_col].to_numpy(), n_boot,
            np.random.default_rng([seed, zlib.crc32(model.encode())]),
        )

        row = {"model": model, "n_params": models_meta[model][1],
               "family": family_of(model),
               "n_train": train.height, "n_holdout": holdout.height,
               "n_boot_valid": int(np.isfinite(replicates["r2_ab"]).sum())}
        for column in DECOMPOSITION_COLUMNS:
            draws = replicates[column]
            row[column] = point[column]
            row[f"{column}_se"] = float(np.nanstd(draws, ddof=1))
            row[f"{column}_lo"] = float(np.nanpercentile(draws, 100 * alpha / 2))
            row[f"{column}_hi"] = float(np.nanpercentile(draws, 100 * (1 - alpha / 2)))
        rows.append(row)
    return pl.DataFrame(rows).pipe(with_lang_size)


def _bootstrap_holdout(a_train, b_train, y_train, a_holdout, b_holdout, y_holdout,
                       clusters: np.ndarray, n_boot: int,
                       rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Redo the decomposition on `n_boot` cluster resamples of the holdout.

    Args:
        a_train: Train scores for `metric_a`, held fixed across replicates.
        b_train: Train scores for `metric_b`, held fixed.
        y_train: Train labels, held fixed.
        a_holdout: Holdout scores for `metric_a`, resampled by cluster.
        b_holdout: Holdout scores for `metric_b`, resampled by cluster.
        y_holdout: Holdout labels, resampled by cluster.
        clusters: Cluster id per holdout row. Whole clusters are drawn with
            replacement, as many as the holdout has.
        n_boot: Number of replicates.
        rng: Seeded generator.

    Returns:
        Dict mapping each of `DECOMPOSITION_COLUMNS` to an array of `n_boot`
        draws, `nan` where a replicate was degenerate.
    """
    clusters = np.asarray(clusters)
    unique_clusters = np.unique(clusters)
    rows_per_cluster = {c: np.where(clusters == c)[0] for c in unique_clusters}

    draws = {column: np.empty(n_boot) for column in DECOMPOSITION_COLUMNS}
    for replicate in range(n_boot):
        drawn = rng.choice(unique_clusters, size=unique_clusters.size, replace=True)
        idx = np.concatenate([rows_per_cluster[c] for c in drawn])
        values = decompose_r2(**efron_pseudo_r2(
            a_train, b_train, y_train, a_holdout[idx], b_holdout[idx], y_holdout[idx]))
        for column in DECOMPOSITION_COLUMNS:
            draws[column][replicate] = values[column]
    return draws


if __name__ == "__main__":
    # Synthetic check: `b` overlaps `a` heavily and adds little beyond it, so
    # shared_fraction_b should come out high and unique_b small. The asserts
    # are the identities that make the LMG numbers trustworthy.
    rng = np.random.default_rng(0)
    n = 3000
    a = rng.normal(size=n)
    b = 0.75 * a + 0.25 * rng.normal(size=n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(1.3 * a + 0.05 * b)))).astype(float)
    clusters = np.repeat(np.arange(n // 3), 3)          # 3 rows per item

    to_percentile_a, to_percentile_b = fit_percentile_transform(a), fit_percentile_transform(b)
    a_pct, b_pct = to_percentile_a(a), to_percentile_b(b)
    scores = (a_pct, b_pct, y, a_pct, b_pct, y)         # in-sample: train == holdout

    d = decompose_r2(**efron_pseudo_r2(*scores))
    print(f"R2_a = {d['r2_a']:.4f}   R2_b = {d['r2_b']:.4f}   R2_ab = {d['r2_ab']:.4f}")
    print(f"common = {d['common']:.4f}   unique_b = {d['unique_b']:.4f}   "
          f"lmg_b = {d['lmg_b']:.4f}")
    print(f"shared_fraction_b = {d['shared_fraction_b']:.4f}   "
          f"lmg_share_b = {d['lmg_share_b']:.4f}   (b is largely redundant with a)")

    assert abs(d["lmg_a"] + d["lmg_b"] - d["r2_ab"]) < 1e-9, "LMG must sum to R2_ab"
    assert abs(d["lmg_share_a"] + d["lmg_share_b"] - 1) < 1e-9, "shares must sum to 1"
    assert abs(d["lmg_b"] - (d["unique_b"] + 0.5 * d["common"])) < 1e-12
    print("identities hold: lmg_a + lmg_b == R2_ab, lmg_b == unique_b + common/2")

    draws = _bootstrap_holdout(*scores, clusters, n_boot=300, rng=rng)
    lmg_b = draws["lmg_b"]
    print(f"lmg_b = {d['lmg_b']:.4f}   bootstrap SE = {np.nanstd(lmg_b, ddof=1):.4f}   "
          f"95% CI = ({np.nanpercentile(lmg_b, 2.5):.4f}, "
          f"{np.nanpercentile(lmg_b, 97.5):.4f})")


# ── the shared cache of the bootstrap ───────────────────────────────────────

CACHE_NAME = "commonality_lmg"


def cache_key(df_train: pl.DataFrame, df_holdout: pl.DataFrame, metric_a: str,
              metric_b: str, n_boot: int, models: list[str]) -> dict:
    """The one cache key for `CACHE_NAME`.

    Every notebook that reads the commonality bootstrap must build its key here
    rather than inline. `cache_frame` rebuilds and overwrites the cache whenever
    the key differs, so two notebooks with slightly different keys (one listing
    `COMMONALITY_COLUMNS`, one not) would each rebuild the slow bootstrap after
    the other had run. The bootstrap is seeded (`bootstrap_ci_by_model`,
    `seed=0` combined with each model's name), so a rebuild reproduces the same numbers;
    the cost is time, not correctness. The field order is part of the
    fingerprint and matches the key `M2-absorption.ipynb` used before
    this helper existed.
    """
    try:
        from notebooks.utils import frame_fingerprint
    except ImportError:
        from utils import frame_fingerprint
    return {"metric_a": metric_a, "metric_b": metric_b, "n_boot": n_boot,
            "columns": COMMONALITY_COLUMNS, "models": list(models),
            "train": frame_fingerprint(df_train), "holdout": frame_fingerprint(df_holdout)}


def cached_bootstrap_ci_by_model(df_train: pl.DataFrame, metric_a: str, metric_b: str,
                                 df_holdout: pl.DataFrame, models: list[str],
                                 models_meta: dict, family_of: Callable[[str], str],
                                 n_boot: int, force: bool = False) -> pl.DataFrame:
    """`bootstrap_ci_by_model`, read from or written to the shared cache under
    `cache_key`. Use this in every notebook instead of calling `cache_frame`
    with an inline key."""
    try:
        from notebooks.utils import cache_frame
    except ImportError:
        from utils import cache_frame
    return cache_frame(
        CACHE_NAME,
        lambda: bootstrap_ci_by_model(df_train, metric_a, metric_b, df_holdout,
                                      models=models, models_meta=models_meta,
                                      family_of=family_of, n_boot=n_boot),
        key=cache_key(df_train, df_holdout, metric_a, metric_b, n_boot, models),
        force=force)
