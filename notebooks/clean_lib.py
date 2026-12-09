"""Diagnostics, plotting and size-trend fitting for the popqa-quad analyses.

Shared constants and primitives live in `utils.py`; mAP, LOCO and Rel-AP
live in `performance_eval.py`. Both are re-exported here so existing
notebooks that call `lib.<name>` keep working.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FormatStrFormatter
from scipy.stats import t as t_dist

try:
    from notebooks.performance_eval import *  # noqa: F403
    from notebooks.utils import *  # noqa: F403
except ImportError:  # run from inside notebooks/
    from performance_eval import *  # noqa: F403
    from utils import *  # noqa: F403


# ── McNemar's test: pairwise per-item decisions ─────────────────────────────


# ── model-size gain table (for the mixed-effects model) ────────────────────


# ── plotting ─────────────────────────────────────────────────────────────


def plot_ap_by_model_row(
        df_map, metrics=("forward_ptp", "bayes_factor_mean"),
        model_sets=MODEL_SETS, metric_colors=METRIC_COLORS, metric_labels=METRIC_LABELS,
        figsize=(7.1, 2.0), ylim=(0.48, 0.92), pi=0.5, yticks=(0.5, 0.6, 0.7, 0.8, 0.9),
        fontsize=6.5):
    """Same grouped-bar encoding as `plot_ap_by_model_set_compact`, laid out as
    a *single* row of family panels for a full-text-width, ~2 in tall slot.

    All 25 models sit side by side, so the 50 bars are about a third as wide as
    in the two-row version. Two things buy that width back: the panels are
    given horizontal space in proportion to how many models they hold (so bars
    are equally wide everywhere), and the tick labels are cut down to the model
    *size* alone, with the family and (where it is shared) the version
    hoisted into the panel title. Panels whose sizes are not unique (Phi-3-14B
    vs. Phi-4-14B) get the version back on a second label line.

    Args:
        df_map: Long table with `metric`, `model`, `val`, `low_ci`, `high_ci`,
            as returned by `return_map_table`.
        metrics: Metrics to draw per model, left to right within each group.
        model_sets: Family groupings; one panel each, in this order.
        metric_colors: Metric -> bar face colour.
        metric_labels: Metric -> legend label.
        figsize: Inches. Defaults to full text width by ~2 in.
        ylim: Y range; widened downwards if it would clip the chance line.
        pi: Class prior, drawn as the dashed chance line. `None` omits it.
        yticks: Explicit y ticks, shown on the leftmost panel only.
        fontsize: Point size for ticks, titles, axis label and legend. Already
            at the 6-7 pt floor, so the figure must be placed at `figsize`
            width and not scaled down.

    Returns:
        The figure, ready for `save_figure`.
    """
    df = df_map.to_pandas()
    n_metrics = len(metrics)
    if pi is not None and pi < ylim[0]:
        ylim = (pi - 0.02, ylim[1])

    # Bars nearly touch within a model and the gap between models is small:
    # at this width the group is the thing to read, not the individual bar.
    bar_width, bar_gap, group_gap = 0.9, 0.08, 0.5
    step = bar_width + bar_gap
    group_width = n_metrics * step - bar_gap

    fig = plt.figure(figsize=figsize)
    grid = GridSpec(1, len(model_sets), figure=fig,
                    width_ratios=[len(s) for s in model_sets], wspace=0.08,
                    top=0.80, bottom=0.20, left=0.062, right=0.998)
    ref_ax = None

    for c, set_models in enumerate(model_sets):
        ax = fig.add_subplot(grid[c])
        if ref_ax is None:
            ref_ax = ax
        else:
            ax.sharey(ref_ax)

        group_starts = np.arange(len(set_models)) * (group_width + group_gap)
        for model_idx, model in enumerate(set_models):
            for metric_idx, metric in enumerate(metrics):
                sub = df[(df["metric"] == metric) & (df["model"] == model)]
                if sub.empty:
                    continue
                row = sub.iloc[0]
                height = 0.0 if pd.isna(row["val"]) else row["val"]
                bar_kwargs: dict[str, Any] = dict(
                    color=metric_colors[metric], alpha=0.95,
                    edgecolor="black", linewidth=0.6)
                if height > 0 and not pd.isna(row.get("low_ci", np.nan)):
                    bar_kwargs["yerr"] = [[height - row["low_ci"]], [row["high_ci"] - height]]
                    bar_kwargs["error_kw"] = dict(ecolor="black", capsize=0, elinewidth=0.6)
                ax.bar(group_starts[model_idx] + metric_idx * step + bar_width / 2, height,
                       bar_width, **bar_kwargs)

        panel_title, tick_labels = _row_panel_labels(set_models)
        if pi is not None:
            ax.axhline(pi, color="black", lw=0.5, ls="--", alpha=0.55, zorder=2)
        ax.set_ylim(ylim)
        ax.set_xlim(-0.35, group_starts[-1] + group_width + 0.35)
        ax.set_xticks(group_starts + group_width / 2)
        ax.set_xticklabels(tick_labels, fontsize=fontsize, linespacing=0.95)
        ax.set_yticks(list(yticks))
        ax.set_title(panel_title, fontsize=fontsize, pad=2.0)
        ax.tick_params(axis="x", length=1.5, pad=1.0)
        ax.tick_params(axis="y", labelsize=fontsize, length=1.8, pad=1.0)
        ax.spines[["top", "right"]].set_visible(False)
        if c == 0:
            ax.set_ylabel("Average Precision", fontsize=fontsize, labelpad=1)
        else:
            ax.tick_params(labelleft=False)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)

    handles = [plt.Rectangle((0, 0), 1, 1, fc=metric_colors[m], alpha=0.95,
                             edgecolor="black", linewidth=0.6) for m in metrics]
    fig.legend(handles, [metric_labels[m] for m in metrics], ncol=n_metrics,
               loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False,
               fontsize=fontsize, handlelength=1.1, handleheight=0.85,
               columnspacing=1.0, handletextpad=0.3)
    return fig


def _row_panel_labels(set_models):
    """Panel title plus the shortest per-model tick label that stays unique.

    Names are `Family[-version]-size`. The family goes in the title, together
    with the version when the panel shares one exactly (`Gemma-3`) or shares a
    major (`Llama-3`, covering 3.1/3.2/3.3). Tick labels are then just the
    size, short enough to sit horizontally, which is what makes a single row
    fit. If two models in the panel have the same size, the version comes back
    as a second line (`14B` / `v3`) so they stay distinguishable."""
    full = [MODELS_META.get(m, (m.lstrip("_"), None))[0] for m in set_models]
    parts = [f.split("-") for f in full]
    family = parts[0][0]
    sizes = [p[-1] for p in parts]

    if not all(len(p) > 2 for p in parts):  # e.g. SmolLM2-135M: no version field
        return family, sizes

    versions = [p[1] for p in parts]
    majors = {v.split(".")[0] for v in versions}
    if len(set(versions)) == 1:
        title = f"{family}-{versions[0]}"
    elif len(majors) == 1:
        title = f"{family}-{majors.pop()}"
    else:
        title = family

    if len(set(sizes)) == len(sizes):
        return title, sizes
    return title, [f"{s}\nv{v}" for s, v in zip(sizes, versions)]


# ── hypothesis: does a bigger model's P(Y|X) already capture relevance? ────
#
# The model-size mixed model in the main notebook fits `gain ~
# log(n_params)`, i.e. mAP(metric) - mAP(forward_ptp). A shrinking gain
# is consistent with the hypothesis, but it's also consistent with two very
# different mechanisms: (a) forward_ptp's own separation of True/Other
# improves faster with scale (it's "catching up"), or (b) the corrected
# metric's own separation stays flat or declines with scale. Fitting each
# metric's *own* mAP trend separately (not just the gain) decomposes which
# one is actually happening.


# Shared visual grammar for "per-model points + fitted size trend" panels
# (commonality analysis, rank agreement, ...) so those figures read as one
# family in the manuscript. Position in the list = position in the panel's
# series list, not a fixed meaning for a given quantity.
def fit_line_vs_size(diag: pl.DataFrame, value_col: str) -> dict:
    """Plain least-squares line of `value_col` against `log_n_params`.

    For per-model quantities that have no standard error of their own (a
    Spearman rho, a distance correlation), so there is nothing to
    inverse-variance weight and no `metafor` meta-regression to run. The
    uncertainty here therefore comes from the scatter of the models about the
    line (the residual variance), not from each model's own precision.

    Args:
        diag: One row per model, with `log_n_params` and `value_col`.
        value_col: Quantity to regress on `log_n_params`.

    Returns:
        Dict with `slope`, `intercept`, `se`, `p` (two-sided t test on the
        slope), `dof`, `resid_var` (the residual variance `sigma^2`), and the
        `vcov`/`vcov_names` of the two coefficients. `trend_band` uses those to
        draw either band: `"ci"` for the confidence band on the line, `"pi"`
        for the prediction band, which adds `sigma^2` and so describes where a
        model of that size would fall. Rows with a non-finite `value_col` or
        `log_n_params` are dropped.
    """
    check_lang_size(diag)
    x = np.asarray(diag["log_n_params"].to_numpy(), float)
    y = np.asarray(diag[value_col].to_numpy(), float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]

    X = np.column_stack([np.ones(x.size), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = x.size - 2
    resid_var = float(resid @ resid) / dof
    vcov = resid_var * np.linalg.inv(X.T @ X)
    se = float(np.sqrt(vcov[1, 1]))
    return {
        "value_col": value_col,
        "slope": float(beta[1]), "intercept": float(beta[0]),
        "se": se, "p": float(2 * t_dist.sf(abs(beta[1] / se), dof)), "dof": dof,
        "resid_var": resid_var,
        "vcov": vcov, "vcov_names": ["(Intercept)", "log_n_params"],
    }


def fit_trend(diag, value_col: str, se_col: str | None = "auto",
               grid: np.ndarray | None = None, test: str = "knha", **meta_kwargs) -> dict:
    """Trend of a per-model quantity against `log_n_params`, weighted when it can be.

    One entry point for every size trend in the analysis, so that the choice of
    estimator follows from the data rather than from which helper a cell
    happened to call. Two cases, and the difference matters: the same
    series can give materially different p-values under the two:

    * The per-model estimate has a standard error of its own (a bootstrapped
      commonality component, a LOCO increment, a fitted coefficient). Then the
      right tool is `r_utils.fit_meta`: `metafor::rma` treats that SE as the
      known sampling variance and estimates only the *additional* between-model
      heterogeneity on top of it.
    * It does not (a Spearman rho, a GCM z). Then there is nothing to weight,
      and the uncertainty can only come from the scatter of models about the
      line (`fit_line_vs_size`).

    Args:
        diag: One row per model, polars or pandas, with `log_n_params`.
        value_col: Quantity to regress on `log_n_params`.
        se_col: Column holding the per-model SE. `"auto"` (the default) uses
            `f"{value_col}_se"` when the frame has it and falls back to
            unweighted least squares when it does not. Pass `None` to force the
            unweighted fit even when an SE column exists.
        grid: log10-parameter values for a `metafor` prediction table. Ignored
            on the unweighted branch, which gets its bands from `trend_band`.
        test: Passed to `fit_meta`; `"knha"` is the small-`k` default.
        **meta_kwargs: Forwarded to `fit_meta` (`method`, `mods`).

    Returns:
        The dict from whichever fit ran, plus `kind` (`"meta"` or `"ols"`) and
        the `se_col` used. Both carry `slope`/`se`/`p`/`intercept` and a
        `vcov`/`vcov_names` pair that `trend_band`, `supt_multiplier` and
        `draw_points_with_trend` consume unchanged.

    Notes:
        Report `kind` alongside any slope that goes into the manuscript. The
        two estimators answer slightly different questions. `"meta"` asks
        whether the *effects* trend given their measurement error, `"ols"` asks
        whether the *point estimates* do, and a series can be significant
        under one and not the other. The `"meta"` branch needs `rpy2` and R
        `metafor`; the `"ols"` branch imports neither.
    """
    frame = diag if isinstance(diag, pl.DataFrame) else pl.from_pandas(diag)
    if se_col == "auto":
        se_col = f"{value_col}_se" if f"{value_col}_se" in frame.columns else None

    if se_col is None:
        return fit_line_vs_size(frame, value_col) | {"kind": "ols", "se_col": None}

    if se_col not in frame.columns:
        raise ValueError(f"{se_col!r} not in frame; pass se_col=None for an unweighted fit")
    try:
        from notebooks.r_utils import fit_meta
    except ImportError:
        from r_utils import fit_meta
    trend = fit_meta(frame.to_pandas(), value_col, se_col, grid=grid, test=test, **meta_kwargs)
    return trend | {"kind": "meta"}


TREND_SERIES_STYLE = [
    {"color": "#E69F00", "marker": "o"},
    {"color": "#009E73", "marker": "s"},
    {"color": "#CC79A7", "marker": "^"},
]


def draw_points_with_trend(ax, n_params, values, trend=None, color="#0072B2",
                            marker="o", label=None, x_grid=None, band_alpha=0.16,
                            yerr=None, band_kind="ci"):
    """Draw one series as unconnected per-model markers plus, optionally, its
    fitted size trend with one or more uncertainty bands.

    `band_kind` picks which band(s) `trend_band` should supply: a single name
    or a sequence of them. The two that answer different questions are
    `"ci"` (where the *trend* is, i.e. how well the line is pinned down) and
    `"pi"` (where a *model of that size* lands, which additionally carries the
    between-model heterogeneity `tau2` and so is much wider whenever the points
    scatter about the line). Passing `("pi", "ci")` draws both, widest first
    and fainter, so the reader can see the trend's precision without mistaking
    it for the spread of the models. `"pi"` needs a trend from
    `fit_meta(..., grid=...)`; bands a trend cannot supply are skipped rather
    than raising, so panels fitted with `fit_line_vs_size` still draw.

    Markers are unconnected on purpose: each point is a separate model, so a
    connecting line would imply a trajectory that does not exist, and the x
    spacing reflects which sizes happen to have been released rather than
    anything continuous.

    Pass `yerr` (as `[lower, upper]` offsets) when the per-model estimate has
    its own interval, e.g. the Wald CI on a per-model GLMM coefficient. The
    band and the per-point bars answer different questions (how well the
    trend across models is pinned down, versus how well each model's own
    estimate is), so a panel that has both should show both.

    Returns the `x_grid` actually used.
    """
    point_kwargs = dict(color=color, markersize=4.5, markeredgecolor="white",
                        markeredgewidth=0.4, alpha=0.85, zorder=3,
                        label=f"{label}" if label else None)
    if yerr is None:
        ax.plot(n_params, values, marker, linestyle="none", **point_kwargs)
    else:
        ax.errorbar(n_params, values, yerr=yerr, fmt=marker, linestyle="none",
                    ecolor=color, elinewidth=0.8, capsize=0, **point_kwargs)
    if trend is None:
        return x_grid
    if x_grid is None:
        logs = np.log10(np.asarray(n_params, dtype=float))
        x_grid = np.linspace(logs.min(), logs.max(), 200)
    kinds = (band_kind,) if isinstance(band_kind, str) else tuple(band_kind)
    fitted, bands = None, []
    for kind in kinds:
        try:
            line, lo, hi = trend_band(trend, x_grid, kind=kind)
        except (KeyError, ValueError):        # this fit cannot supply that band
            continue
        fitted = line if fitted is None else fitted
        if lo is not None and hi is not None:
            bands.append((float(np.mean(hi - lo)), lo, hi))
    if fitted is None:                        # no band available: draw the line alone
        fitted = trend["intercept"] + trend["slope"] * x_grid

    # widest band first and fainter, so a narrow inner band stays legible
    for rank, (_, lo, hi) in enumerate(sorted(bands, key=lambda b: -b[0])):
        ax.fill_between(10 ** x_grid, lo, hi, color=color, lw=0, zorder=1,
                        alpha=band_alpha * (0.55 if rank == 0 and len(bands) > 1 else 1.0))
    ax.plot(10 ** x_grid, fitted, "-", color=color, linewidth=1.8, zorder=2,
            label=f"Trend: {trend['slope']:.3f}")
    ax.spines[["bottom", "left"]].set_linewidth(1.2)
    return x_grid

def plot_trend_vs_size(frame, value_cols, labels=None, trends=None, yerr="auto",
                        ax=None, figsize=(4.6, 3.4), ylabel=None,
                        xlabel="Language-only Parameters (billions, log)", title="", ylim=None,
                        hline=None, band_kind="ci", legend_loc="best",
                        label_fontsize=9, tick_labelsize=8, y_decimals=None,
                        size_col="n_params_lang", **trend_kwargs):
    """One per-model series (or several) against model size: markers, fitted
    trend, trend band, and each model's own interval.

    The frame-to-figure wrapper around `fit_trend` and `draw_points_with_trend`,
    so a size trend is one call from a cached table. Fits any column not already
    present in `trends` with `fit_trend`, which means the estimator follows the
    frame's own SE columns rather than the caller's memory of which helper to
    use.

    Two uncertainties are drawn, and they answer different questions: the band
    is how well the *trend across models* is pinned down, the per-point bars are
    how well *each model's own estimate* is. A series that carries both should
    show both. A tight band over wide bars means the models differ,
    a wide band over tight bars means too few models to place the line.

    Args:
        frame: One row per model, polars or pandas, with `size_col` and
            `log_n_params` (= log10 of it, the term every trend is fitted on).
        value_cols: Column name, or sequence of them for overlaid series.
        labels: Legend labels keyed by column name; the column name is used
            where absent.
        trends: Pre-fitted trends keyed by column name, e.g. to reuse a fit or
            to force `se_col=None`. Columns not present here are fitted here.
        yerr: `"auto"` derives per-point bars from `f"{col}_lo"`/`f"{col}_hi"`
            when the frame has them, else from `f"{col}_se"` as +/-1.96 SE, else
            draws none. Pass `None` to suppress the bars on every series, or
            `[lower, upper]` offsets to set them directly. A dict keyed by
            column name applies either of those per series, and leaves any
            column it does not mention on `"auto"`.
        ax: Draw into an existing axis (for multi-panel figures) instead of
            creating a figure.
        band_kind: Passed to `draw_points_with_trend`; `"ci"`, `"pi"`, or both.
        legend_loc: Matplotlib legend location, or `None` to draw no legend.
            Set it explicitly in a multi-panel row, where `"best"` is
            chosen per panel and can land on the points.
        y_decimals: Fix the y tick labels to this many decimal places. Left
            `None`, matplotlib picks per panel, so a row can show `0.05` beside
            `0.050` and read as though the panels were formatted differently.
        size_col: Size in billions for the x positions. Defaults to the
            language-only count `n_params_lang` (`utils.N_LANG`), the axis the
            trends are fitted on, so points, line and band share one axis.
        **trend_kwargs: Forwarded to `fit_trend` for the columns fitted here.

    Returns:
        `(fig, trends)`: the figure the series were drawn into, and the dict
        of fitted trends keyed by column, so slopes can be reported without
        refitting.

    Notes:
        Bounded quantities (a correlation, a shared fraction) should keep the
        default `band_kind="ci"`. A prediction band assumes normal,
        homoskedastic residuals and will run past the bound without meaning
        anything there.
    """
    df = frame.to_pandas() if hasattr(frame, "to_pandas") else frame
    if size_col not in df.columns:
        raise KeyError(f"{size_col!r} not in frame; pass it through `with_lang_size` first")
    # the x axis must be the one the trends are fitted on, or the line is misplaced
    if "log_n_params" in df.columns and not np.allclose(np.log10(df[size_col].astype(float)),
                                                       df["log_n_params"].astype(float)):
        raise ValueError(f"log_n_params is not log10({size_col}); points and fit would disagree")
    df = df.sort_values(size_col)
    cols = (value_cols,) if isinstance(value_cols, str) else tuple(value_cols)
    labels, trends = labels or {}, dict(trends or {})

    fig, ax = (plt.subplots(figsize=figsize) if ax is None else (ax.figure, ax))
    x_grid = np.linspace(np.log10(df[size_col].min()), np.log10(df[size_col].max()), 200)
    for i, col in enumerate(cols):
        if col not in trends:
            # `metafor` computes its bands with the same random-effects weights
            # and tau2 it fitted with, so hand it the drawing grid rather than
            # falling back to the fixed-effects vcov. `fit_meta` refuses a grid
            # for a non-default moderator (a quadratic size term, say), which is
            # not a reason to refuse to draw; fall back to the vcov band.
            try:
                trends[col] = fit_trend(df, col, **{"grid": x_grid, **trend_kwargs})
            except ValueError:
                trends[col] = fit_trend(df, col, **trend_kwargs)
        # A dict entry overrides this column; a column the dict does not mention
        # keeps the automatic behaviour, so `{"unique_b": None}` suppresses that
        # one series rather than every series. Test the `"auto"` sentinel by
        # type: `yerr != "auto"` is elementwise for an array of offsets, and
        # `if` on the result raises.
        spec = yerr[col] if isinstance(yerr, dict) and col in yerr else \
               "auto" if isinstance(yerr, dict) else yerr
        if not (isinstance(spec, str) and spec == "auto"):
            bars = spec
        elif {f"{col}_lo", f"{col}_hi"} <= set(df.columns):
            bars = np.vstack([df[col] - df[f"{col}_lo"], df[f"{col}_hi"] - df[col]])
        elif f"{col}_se" in df.columns:
            bars = np.vstack([1.959964 * df[f"{col}_se"]] * 2)
        else:
            bars = None
        style = TREND_SERIES_STYLE[i % len(TREND_SERIES_STYLE)]
        draw_points_with_trend(ax, df[size_col], df[col], trend=trends[col],
                               label=labels.get(col, col), x_grid=x_grid, yerr=bars,
                               color=style["color"], marker=style["marker"],
                               band_kind=band_kind)

    if hline is not None:
        ax.axhline(hline, color="black", lw=0.8, ls="--", alpha=0.4, zorder=0)
    ax.set_xscale("log")
    ax.set_xlabel(xlabel, fontsize=label_fontsize)
    ax.set_ylabel(ylabel or (labels.get(cols[0], cols[0]) if len(cols) == 1 else ""),
                  fontsize=label_fontsize)
    
    ax.set_title(title, fontsize=label_fontsize + 1)
    # ax.tick_params(labelsize=tick_labelsize)
    ax.tick_params(axis="x", labelsize=tick_labelsize, length=1.8, pad=1, width=1)
    ax.tick_params(axis="y", labelsize=tick_labelsize, length=1.8, pad=1, width=1)
    if y_decimals is not None:
        # Fixed decimals rather than matplotlib's significant-figure choice, so
        # panels in one row agree instead of showing 0.05 beside 0.050.
        ax.yaxis.set_major_formatter(FormatStrFormatter(f"%.{y_decimals}f"))
    if ylim:
        ax.set_ylim(ylim)
    if legend_loc is not None:
        ax.legend(fontsize=tick_labelsize, frameon=False, loc=legend_loc,
                  handletextpad=0.4, labelspacing=0.3, borderaxespad=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig, trends


def _trend_vcov(trend: dict) -> tuple[np.ndarray, int, int]:
    """Fixed-effects vcov of a fitted trend plus the (intercept, slope) index
    positions, accepting either the `lmerTest` naming (`(Intercept)`) or the
    `metafor` naming (`intrcpt`)."""
    vcov, names = trend.get("vcov"), trend.get("vcov_names")
    if vcov is None or names is None:
        raise ValueError("trend has no vcov; refit with fit_trend")
    icpt = next(n for n in ("(Intercept)", "intrcpt") if n in names)
    return np.asarray(vcov, dtype=float), names.index(icpt), names.index("log_n_params")


def supt_multiplier(trend: dict, x_grid: np.ndarray, alpha: float = 0.05,
                     n_sim: int = 20000, seed: int = SEED) -> float:
    """Simultaneous-band multiplier for a linear trend: the 1-alpha quantile of
    sup_x |x'(b - b_hat)| / se(x) under MVN(b_hat, V_hat).

    Compare against `t.ppf(1 - alpha/2, dof)` (~1.96-2.07 here) to see the
    price of a whole-curve statement; it is typically 1.3-1.5x for two
    parameters over a range this wide.
    """
    vcov, i0, i1 = _trend_vcov(trend)
    V = vcov[np.ix_([i0, i1], [i0, i1])]
    X = np.column_stack([np.ones_like(x_grid), x_grid])
    se = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", X, V, X), 1e-300, None))

    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(np.zeros(2), V, size=n_sim)      # centered
    sup_t = np.abs(draws @ X.T / se).max(axis=1)
    return float(np.quantile(sup_t, 1 - alpha))


def _supt_band(trend: dict, x_grid: np.ndarray, alpha: float = 0.05, **kwargs):
    vcov, i0, i1 = _trend_vcov(trend)
    fitted = trend["intercept"] + trend["slope"] * x_grid
    var = vcov[i0, i0] + 2.0 * x_grid * vcov[i0, i1] + x_grid ** 2 * vcov[i1, i1]
    half = supt_multiplier(trend, x_grid, alpha=alpha, **kwargs) * np.sqrt(np.clip(var, 0.0, None))
    return fitted, fitted - half, fitted + half


def trend_band(trend: dict, x_grid: np.ndarray, alpha: float = 0.05, kind: str = "ci"):
    """Fitted line and pointwise band for a fitted size trend, evaluated on
    `x_grid` (in log10 parameters). Handles both fit types the notebook uses.

    If `trend` carries a `pred` table (from `fit_meta(..., grid=...)`, i.e. a
    `metafor` meta-regression), that table is interpolated onto `x_grid` and
    `kind` selects which band: `"ci"` for the confidence band on the mean
    trend, or `"pi"` for the prediction band, which additionally includes the
    between-model heterogeneity `tau2`. Use `"ci"` to say "this is where the
    trend is"; use `"pi"` to say "this is where the next model would land".

    `kind="supt"` returns a *simultaneous* band instead: the multiplier is the
    1-alpha quantile of sup_x |x'(b - b_hat)| / se(x), estimated by sampling
    from MVN(b_hat, V_hat). A pointwise band has 95% coverage at each x
    separately, so the whole fitted line sits inside it with probability well
    under 95%; a statement about the entire curve ("the gap stays below zero
    up to X") needs the simultaneous version. Requires a vcov, and is a
    Wald-type approximation (it takes the sampling distribution of the fixed
    effects as normal with the reported covariance).

    Otherwise it falls back to the fixed-effects covariance path below, for
    `fit_line_vs_size` results.

    The band comes from the fixed-effects covariance,
    Var(y_hat(x)) = V00 + 2x*V01 + x^2*V11, so it is narrowest near the mean
    model size and widens toward both ends,
    since the extremes are supported by fewer models. The multiplier uses the
    Satterthwaite dof reported by `lmerTest`.

    Returns `(fitted, lo, hi)`; `lo`/`hi` are `None` when the vcov was
    unavailable, so callers can degrade to drawing the line alone.
    """
    if kind == "supt":
        return _supt_band(trend, x_grid, alpha=alpha)

    pred = trend.get("pred")
    if pred is not None and len(pred):
        xs = np.asarray(pred["log_n_params"], dtype=float)
        order = np.argsort(xs)
        interp = lambda col: np.interp(x_grid, xs[order], np.asarray(pred[col], dtype=float)[order])
        lo_col, hi_col = f"{kind}_lo", f"{kind}_hi"
        if lo_col not in pred.columns:
            raise KeyError(f"{kind!r} band not in pred table; have {list(pred.columns)}")
        return interp("pred"), interp(lo_col), interp(hi_col)

    fitted = trend["intercept"] + trend["slope"] * x_grid
    if trend.get("vcov") is None or trend.get("vcov_names") is None:
        return fitted, None, None

    # `_trend_vcov` accepts both the lmerTest `(Intercept)` and the metafor
    # `intrcpt` naming; indexing on the first alone silently cost every
    # `metafor` trend fitted without `grid=` its band, since the resulting
    # ValueError is swallowed by `draw_points_with_trend`.
    vcov, i0, i1 = _trend_vcov(trend)
    var = (vcov[i0, i0] + 2.0 * x_grid * vcov[i0, i1] + x_grid ** 2 * vcov[i1, i1])
    if kind == "pi":
        # where a model of that size lands, not where the line is: add the
        # scatter of the models about the line
        if "resid_var" not in trend:
            raise KeyError("'pi' band needs 'resid_var'; this fit reports only "
                           "the coefficient covariance, so only 'ci' is available")
        var = var + trend["resid_var"]
    t_crit = t_dist.ppf(1 - alpha / 2, trend.get("dof", max(len(x_grid) - 2, 1)))
    half = t_crit * np.sqrt(np.clip(var, 0.0, None))
    return fitted, fitted - half, fitted + half
