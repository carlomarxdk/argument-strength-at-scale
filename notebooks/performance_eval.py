"""Performance evaluation of the scores, per model.

- Average performance: cluster-bootstrap mAP per model x metric (`return_map_table`),
  and the paired AP difference of two raw scores (`paired_ap_diff_by_model`).
- Incremental and replacement gains from a held-out logistic fit:
  `d` = AP_PR - AP_P, Rel-AP (`headroom`), `raw_gain` = AP_R - AP_P and the
  Shapley split (`loco_ap_by_model`, `shapley_ap_split`).
- In-sample Rel-AP of a combined score (`rel_ap_by_model`).
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl

try:
    from notebooks.utils import (
        MODELS,
        MODELS_META,
        METRICS,
        N_BOOT,
        SEED,
        cluster_bootstrap_ap,
        family_of,
        fit_percentile_transform,
        true_vs_false_labels,
        true_vs_other_labels,
        with_lang_size,
    )
except ImportError:  # run from inside notebooks/
    from utils import (
        MODELS,
        MODELS_META,
        METRICS,
        N_BOOT,
        SEED,
        cluster_bootstrap_ap,
        family_of,
        fit_percentile_transform,
        true_vs_false_labels,
        true_vs_other_labels,
        with_lang_size,
    )

# Version tag for the columns `loco_ap_by_model` returns, used as the
# `"columns"` entry of its cache key. `cache_frame` keys on inputs, not code, so
# bump this whenever the output columns change. Every notebook that caches the
# fit under "rel_ap_logistic" reads the tag from here; two notebooks with
# different tags would rebuild the shared cache over each other on every run.
LOCO_COLUMNS = "headroom_ci+shapley+raw_gain+share_nan+ap_ci+ap_se"


# ── average performance ─────────────────────────────────────────────────────

def return_map_table(lf: pl.DataFrame, metrics: list[str] = METRICS, mode: str = "t-vs-o",
                      cluster_on: str = "set_id", models: list[str] = MODELS, n_boot: int = N_BOOT) -> pl.DataFrame:
    """Per model x metric mAP, with cluster-bootstrap CIs."""
    rows = []
    for model in models:
        group = lf.filter(pl.col("model_name") == model)
        if group.is_empty():
            continue
        if mode == "t-vs-f":
            mask, y_true = true_vs_false_labels(group["label"].to_numpy())
        elif mode == "t-vs-o":
            mask, y_true = true_vs_other_labels(group["label"].to_numpy())
        else:
            raise ValueError(f"Invalid mode: {mode}. Use 't-vs-f' or 't-vs-o'.")

        cluster_ids = group[cluster_on].to_numpy()[mask]
        for metric in metrics:
            scores = group[metric].to_numpy()[mask]
            res = cluster_bootstrap_ap(y_true, scores, cluster_ids, n_boot=n_boot, seed=SEED)
            rows.append({
                "model": model, "metric": metric, "val": res["ap"],
                "low_ci": res["ci"][0], "high_ci": res["ci"][1],
                "n_samples": len(y_true),
            })
    df = pl.DataFrame(rows)
    return df.with_columns(pl.col("model").replace_strict({m: v[1] for m, v in MODELS_META.items()}).alias("n_params"))


def paired_ap_diff_by_model(lf: pl.DataFrame, metric_a: str, metric_b: str,
                            mode: str = "t-vs-f", cluster_on: str = "set_id",
                            models: list[str] = MODELS, n_boot: int = N_BOOT,
                            seed: int = SEED, alpha: float = 0.05) -> pl.DataFrame:
    """Difference in average precision between two raw scores, per model.

    Each score ranks the rows on its own (no fit), so this is the AP contrast
    of two scores used as they come, e.g. the forward conditional `P(Y|X)`
    against the backward one `P(X|Y)`.

    Uncertainty is a *paired* cluster bootstrap. `cluster_bootstrap_ap` draws
    its resamples from `seed` and the cluster labels alone, never from the
    scores, so two calls with the same seed and clusters see identical
    resamples; the difference of their `boot` arrays is then a difference on
    matched samples, and its percentiles give the interval. The two APs are
    positively correlated across resamples (same rows, same labels), so this
    interval is narrower than one built from the two marginal intervals.
    With the same `seed`, `n_boot` and rows, `ap_a`/`ap_b` and their
    intervals equal what `return_map_table` reports for each metric.

    Args:
        lf: Rows with `model_name`, `label`, `cluster_on` and both metrics.
        metric_a, metric_b: Scores to compare; the difference is `a - b`.
        mode: `"t-vs-f"` or `"t-vs-o"`, as in `return_map_table`.
        cluster_on: Column grouping dependent rows for the bootstrap.
        models: Model names to include, in output order.
        n_boot: Bootstrap resamples.
        seed: Shared by both `cluster_bootstrap_ap` calls; this pairs them.
        alpha: Two-sided level for the percentile intervals.

    Returns:
        One row per model with `ap_a`, `ap_b` (each with `_lo`/`_hi`/`_se`),
        `diff` (= `ap_a - ap_b`) with `diff_lo`/`diff_hi`/`diff_se`/`diff_p`,
        `n`, `n_params` and `family`. `diff_p` is the bootstrap two-sided tail
        probability, floored at `2 / n_boot`.
    """
    labels = {"t-vs-f": true_vs_false_labels, "t-vs-o": true_vs_other_labels}
    if mode not in labels:
        raise ValueError(f"Invalid mode: {mode}. Use 't-vs-f' or 't-vs-o'.")
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]

    rows = []
    for model in models:
        group = lf.filter(pl.col("model_name") == model)
        if group.is_empty():
            continue
        mask, y = labels[mode](group["label"].to_numpy())
        clusters = group[cluster_on].to_numpy()[mask]
        res = {k: cluster_bootstrap_ap(y, group[m].to_numpy()[mask], clusters,
                                       n_boot=n_boot, seed=seed, alpha=alpha)
               for k, m in (("ap_a", metric_a), ("ap_b", metric_b))}
        boot = res["ap_a"]["boot"] - res["ap_b"]["boot"]
        lo, hi = np.percentile(boot, q)
        p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
        rows.append({
            "model": model, "n_params": MODELS_META[model][1], "family": family_of(model),
            "n": int(mask.sum()),
            **{k: r["ap"] for k, r in res.items()},
            **{f"{k}_{end}": float(v) for k, r in res.items()
               for end, v in (("lo", r["ci"][0]), ("hi", r["ci"][1]), ("se", r["boot"].std(ddof=1)))},
            "diff": res["ap_a"]["ap"] - res["ap_b"]["ap"],
            "diff_lo": float(lo), "diff_hi": float(hi), "diff_se": float(boot.std(ddof=1)),
            "diff_p": max(min(p, 1.0), 2 / n_boot),
        })
    return pl.DataFrame(rows)


# ── leave-one-covariate-out (LOCO) ──────────────────────────────────────────

def shapley_ap_split(ap_a, ap_b, ap_ab, base_rate) -> dict:
    """Shapley split of a two-score model's average precision above chance.

    Each score is credited with the mean of its two marginal gains: entering
    first (its own AP above chance) and entering second (what it adds to the
    other score). The two credits sum exactly to `ap_ab - base_rate`, so
    information the scores share is split evenly rather than given to
    whichever is fitted first, as `d` does. Works elementwise, so bootstrap
    arrays from paired draws give the split per draw.

    Args:
        ap_a, ap_b: AP of each score alone.
        ap_ab: AP of the model using both.
        base_rate: Positive share, the AP of a random ranking.

    Returns:
        `phi_a`, `phi_b` (AP points credited to each) and `share_b`
        (= `phi_b / (ap_ab - base_rate)`, the fraction credited to `b`).
        `share_b` is NaN wherever `ap_ab <= base_rate`: with no AP above
        chance to split, a share is undefined rather than infinite.
    """
    phi_a = 0.5 * ((ap_a - base_rate) + (ap_ab - ap_b))
    phi_b = 0.5 * ((ap_b - base_rate) + (ap_ab - ap_a))
    above = np.asarray(ap_ab - base_rate, dtype=float)
    share_b = np.divide(phi_b, above, out=np.full_like(above, np.nan), where=above > 0)
    return dict(phi_a=phi_a, phi_b=phi_b, share_b=share_b)


def loco_ap_by_model(train: pl.DataFrame, holdout: pl.DataFrame,
                      metric_a: str, metric_b: str, models: list[str] = MODELS,
                      cluster_on: str = "set_id", n_boot: int = N_BOOT,
                      seed: int = SEED, alpha: float = 0.05) -> pl.DataFrame:
    """Incremental average precision from adding `metric_b` to `metric_a`.

    The leave-one-covariate-out contrast: fit `label ~ metric_a` and
    `label ~ metric_a + metric_b` on train, score holdout with both, and take
    the difference in average precision. It asks whether the relevance score
    still pays as a *complement* to the conditional score. It is the companion to
    the paired mAP contrast, which asks whether it pays as a *replacement*.
    Both are in AP, so the two answers are directly comparable.

    Both metrics enter through `fit_percentile_transform` fit on train, the
    same mapping `commonality._percentile_scores` uses, so the two analyses
    describe the same design. This is not cosmetic: `forward_ptp` spans nine
    orders of magnitude, and a model linear in it is badly misspecified. AP is
    rank-based, so for the one-covariate fit any monotone transform is a no-op
    and `ap_a` is unaffected; the entire difference falls on the two-covariate
    fit, where raw values understate `d` by up to 58% relative.

    Uncertainty is a *paired* cluster bootstrap: `cluster_bootstrap_ap` is
    called on both score vectors with the same seed and cluster labels, so it
    draws the same resamples and the difference of its `boot` arrays is a
    difference on matched samples. The fits are held fixed at their train
    values, so the interval covers evaluation noise only. Fitting noise is
    negligible at three parameters and this many rows, but the interval is not
    a claim about the stability of the coefficients.

    Args:
        train: Rows used to fit, with `model_name`, `label`, and both metrics.
        holdout: Disjoint rows used to score, with `cluster_on` present.
        metric_a: The incumbent score (here `forward_ptp`).
        metric_b: The score whose increment is being measured.
        models: Model names to include, in output order.
        cluster_on: Column grouping dependent holdout rows for the bootstrap.
        n_boot: Bootstrap resamples.
        seed: Passed to both `cluster_bootstrap_ap` calls to pair them.
        alpha: Two-sided level for the percentile interval.

    Returns:
        One row per model with `ap_a`, `ap_b`, `ap_ab`, each with its own
        `_lo`/`_hi` percentile interval and bootstrap `_se`, `d` (= `ap_ab - ap_a`), its
        `d_lo`/`d_hi`/`d_se`/`d_p`, `headroom` (= `d / (1 - ap_a)`) with its
        `headroom_lo`/`headroom_hi`/`headroom_se` from the same paired draws,
        `raw_gain` (= `ap_b - ap_a`, `metric_b` as a replacement rather than a
        complement) with `raw_gain_lo`/`raw_gain_hi`/`raw_gain_se`/`raw_gain_p`
        from the same paired draws, the Shapley split of `ap_ab` above chance (`ap_b`, `base_rate`, `phi_a`,
        `phi_b`, `share_b` with `share_b_lo`/`share_b_hi`/`share_b_se` and
        `share_b_n_nan`, the draws left out as undefined; see
        `shapley_ap_split`), plus `n_train`, `n_holdout`, `n_params`,
        `log_n_params` and `family`.

    Notes:
        `headroom` is the fraction of the average precision `metric_a` has left
        on the table that `metric_b` recovers. Report it alongside `d`: `d`
        falls with scale largely because `ap_a` rises, so a declining `d` is
        not by itself evidence that `metric_b` is contributing less. The label
        base rate is identical across models, so the normaliser is comparable
        between rows.

        `d_p` is the bootstrap two-sided tail probability, floored at
        `2 / n_boot`; it cannot resolve p-values below that. A `d_lo` above
        zero is the reportable result, not `d_p`.
    """
    from sklearn.linear_model import LogisticRegression

    rows = []
    for model in models:
        tr = train.filter(pl.col("model_name") == model)
        ho = holdout.filter(pl.col("model_name") == model)
        if tr.is_empty() or ho.is_empty():
            continue

        m_tr, y_tr = true_vs_false_labels(tr["label"].to_numpy())
        m_ho, y_ho = true_vs_false_labels(ho["label"].to_numpy())
        raw_tr = tr.select(metric_a, metric_b).to_numpy()[m_tr]
        raw_ho = ho.select(metric_a, metric_b).to_numpy()[m_ho]
        to_pct = [fit_percentile_transform(raw_tr[:, j]) for j in (0, 1)]
        X_tr = np.column_stack([to_pct[j](raw_tr[:, j]) for j in (0, 1)])
        X_ho = np.column_stack([to_pct[j](raw_ho[:, j]) for j in (0, 1)])

        def score(cols):
            # C=np.inf is the unpenalised fit; `penalty=None` is deprecated in sklearn 1.8.
            # sklearn 1.8 still warns that C is ignored once it maps C=inf to no
            # penalty, which is the intended fit, so that one warning is silenced.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Setting penalty=None will ignore")
                fit = LogisticRegression(C=np.inf, l1_ratio=0, max_iter=1000).fit(X_tr[:, cols], y_tr)
            return fit.predict_proba(X_ho[:, cols])[:, 1]

        clusters = ho[cluster_on].to_numpy()[m_ho]
        res_a = cluster_bootstrap_ap(y_ho, score([0]), clusters, n_boot=n_boot, seed=seed, alpha=alpha)
        res_ab = cluster_bootstrap_ap(y_ho, score([0, 1]), clusters, n_boot=n_boot, seed=seed, alpha=alpha)
        res_b = cluster_bootstrap_ap(y_ho, score([1]), clusters, n_boot=n_boot, seed=seed, alpha=alpha)
        shap = shapley_ap_split(res_a["ap"], res_b["ap"], res_ab["ap"], res_a["base_rate"])
        shap_boot = shapley_ap_split(res_a["boot"], res_b["boot"], res_ab["boot"], res_a["base_rate_boot"])
        # Draws with no AP above chance have an undefined share (NaN); they are
        # left out of the interval and counted in `share_b_n_nan`.
        share_lo, share_hi = np.nanpercentile(shap_boot["share_b"], [100 * alpha / 2, 100 * (1 - alpha / 2)])

        boot = res_ab["boot"] - res_a["boot"]
        lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
        # Same seed, same clusters -> both bootstraps drew identical resamples, so
        # the ratio is formed per draw rather than from the endpoints of `d`.
        rel_boot = boot / (1 - res_a["boot"])
        rel_lo, rel_hi = np.percentile(rel_boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        # Replacement contrast on the same paired draws: `metric_b` alone vs `metric_a` alone.
        gain_boot = res_b["boot"] - res_a["boot"]
        gain_lo, gain_hi = np.percentile(gain_boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        gain_p = 2 * min((gain_boot <= 0).mean(), (gain_boot >= 0).mean())
        rows.append({
            "model": model, "n_params": MODELS_META[model][1], "family": family_of(model),
            "n_train": int(m_tr.sum()), "n_holdout": int(m_ho.sum()),
            "ap_a": res_a["ap"], "ap_ab": res_ab["ap"], "d": res_ab["ap"] - res_a["ap"],
            **{f"{name}_{end}": float(value)
               for name, res in (("ap_a", res_a), ("ap_b", res_b), ("ap_ab", res_ab))
               for end, value in (("lo", res["ci"][0]), ("hi", res["ci"][1]),
                                  ("se", res["boot"].std(ddof=1)))},
            "d_lo": float(lo), "d_hi": float(hi), "d_se": float(boot.std(ddof=1)),
            "d_p": max(min(p, 1.0), 2 / n_boot),
            "headroom": (res_ab["ap"] - res_a["ap"]) / (1 - res_a["ap"]),
            "headroom_lo": float(rel_lo), "headroom_hi": float(rel_hi),
            "headroom_se": float(rel_boot.std(ddof=1)),
            "ap_b": res_b["ap"], "base_rate": res_a["base_rate"],
            "raw_gain": res_b["ap"] - res_a["ap"],
            "raw_gain_lo": float(gain_lo), "raw_gain_hi": float(gain_hi),
            "raw_gain_se": float(gain_boot.std(ddof=1)),
            "raw_gain_p": max(min(gain_p, 1.0), 2 / n_boot),
            "phi_a": float(shap["phi_a"]), "phi_b": float(shap["phi_b"]),
            "share_b": float(shap["share_b"]),
            "share_b_lo": float(share_lo), "share_b_hi": float(share_hi),
            "share_b_se": float(np.nanstd(shap_boot["share_b"], ddof=1)),
            "share_b_n_nan": int(np.isnan(shap_boot["share_b"]).sum()),
        })
    return pl.DataFrame(rows).pipe(with_lang_size).sort("n_params")


def rel_ap_by_model(lf: pl.DataFrame, score_pr: str, score_p: str = "forward_ptp",
                    mode: str = "t-vs-o") -> pl.DataFrame:
    """Relative AP gain of a combined score over `P(Y|X)` alone, per model.

    Rel-AP = (AP_PR - AP_P) / (1 - AP_P): the share of the average precision
    `score_p` leaves on the table that `score_pr` recovers. Both APs are
    computed on the same rows (those where both scores are non-null), so the
    two are directly comparable. Higher scores count as stronger evidence for
    `True`; any monotone score (probability, average rank) works, since AP
    depends only on the ordering.

    Args:
        lf: Rows with `model_name`, `label`, `score_pr` and `score_p`.
        score_pr: The combined score, e.g. an average rank of P and R.
        score_p: The incumbent score.
        mode: `"t-vs-o"` (every non-True row negative) or `"t-vs-f"`
            (True vs False only), as in `return_map_table`. On popqa-quad,
            which has only True and False rows, the two are the same.

    Returns:
        One row per model with `ap_p`, `ap_pr`, `rel_ap` and `n`. No
        uncertainty: use `loco_ap_by_model` for a cluster-bootstrap CI.
    """
    from sklearn.metrics import average_precision_score

    labels = {"t-vs-f": true_vs_false_labels, "t-vs-o": true_vs_other_labels}
    if mode not in labels:
        raise ValueError(f"Invalid mode: {mode}. Use 't-vs-f' or 't-vs-o'.")

    rows = []
    for (model,), group in lf.drop_nulls([score_p, score_pr]).group_by("model_name", maintain_order=True):
        mask, y = labels[mode](group["label"].to_numpy())
        ap_p = average_precision_score(y, group[score_p].to_numpy()[mask])
        ap_pr = average_precision_score(y, group[score_pr].to_numpy()[mask])
        rows.append({"model_name": model, "ap_p": ap_p, "ap_pr": ap_pr,
                     "rel_ap": (ap_pr - ap_p) / (1 - ap_p), "n": len(y)})
    return pl.DataFrame(rows)
