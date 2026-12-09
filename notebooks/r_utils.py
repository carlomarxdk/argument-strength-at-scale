from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.packages import importr


import logging

logging.basicConfig(level=logging.INFO)

if TYPE_CHECKING:
    import pandas as pd


# Set globally once at module load


    
    
def fit_meta(pdf: pd.DataFrame, value_col: str, se_col: str,
                            method: str = "REML", grid: "np.ndarray | None" = None,
                            mods: str = "~ log_n_params", test: str = "z",
                            random: str | None = None, check_size: bool = True) -> dict:
    """Random-effects meta-regression of a per-model effect estimate (with
    a known standard error) against model size, via `metafor::rma`,
    the correct tool for "N per-model effect + SE pairs, plus a
    moderator." Unlike `lmer(weights=1/se**2)`, which re-estimates its
    own residual scale and folds `se_col` in only as a *relative* weight,
    `rma` treats `se_col` as the known, fixed per-model sampling variance
    and estimates only the *additional* between-model heterogeneity
    (tau2) on top of it: each model's total variance is
    `se_col**2 + tau2`, used for both the weighting and the final SE.

    `yi = value_col`, `sei = se_col`, `mods = ~ log_n_params`.

    Returns the moderator (`log_n_params`) slope/se/p/CI, the intercept,
    and the estimated heterogeneity (`tau2`, `I2`; an `I2` close to 100%
    means most of the spread across models is heterogeneity between models,
    not sampling noise in each per-model estimate).

    Pass `grid` (log10-parameter values) to also get a `pred` table from
    `metafor::predict.rma`, with two different bands per grid point:

      `ci_lo`/`ci_hi`  confidence band for the *mean* trend -- how well the
                       fitted line itself is pinned down.
      `pi_lo`/`pi_hi`  prediction band -- where a *new* model's effect would
                       be expected to fall. Wider, because it adds the
                       between-model heterogeneity `tau2` on top.

    Letting `metafor` compute these is deliberate: it applies the same
    random-effects weights and `tau2` used for the fit, which hand-rolled
    `b0 + b1*x +- t*sqrt(...)` algebra on the fixed-effect vcov would not.

    `test` selects the inference method for the moderator. `"z"` (metafor's
    default) uses a normal reference distribution and treats `tau2` as known.
    `"knha"` applies the Knapp-Hartung adjustment: the standard errors get an
    extra scale factor and the reference distribution becomes t with `k - p`
    dof, which is the recommended choice for a small number of estimates
    (k = 25 models with one moderator here) and makes `predict()`'s bands
    t-based too. It usually widens the interval, though not always: when the
    scale factor comes out below 1 the KH interval is *narrower* than the
    unadjusted one, and the usual advice is to report the wider of the two.

    `random` switches to a multilevel model, `metafor::rma.mv`, with the given
    random-effects formula, e.g. `"~ 1 | family/model_name"` for models nested
    in families, so models of one family are not treated as independent draws.
    The per-model `se_col**2` is still the known sampling variance. `rma.mv`
    has no Knapp-Hartung option; `test="knha"` is mapped to its small-sample
    analogue, `test="t"` with `dfs="contain"` (denominator df from the level at
    which the moderator varies). `tau2` is then the total of the variance
    components, `sigma2` gives each one by level (`sigma2_names`), and `I2` is
    the multilevel I^2 of Cheung (2014) / Konstantopoulos (2011): the share of
    total variance that is heterogeneity rather than sampling error, with
    `I2_parts` splitting it by level."""
    # Size must be log10 of language-only N (`utils.N_LANG`). `check_size=False`
    # only for frames whose size term was transformed on purpose (centred by
    # `features._analysis_frame`, or the total-N sensitivity).
    if check_size and "log_n_params" in mods:
        try:
            from notebooks.utils import check_lang_size
        except ImportError:
            from utils import check_lang_size
        check_lang_size(pdf)

    importr("metafor")

    with (ro.default_converter + pandas2ri.converter).context():
        ro.globalenv["pdf"] = ro.conversion.py2rpy(pdf)
        multilevel = {}
        if random is None:
            ro.r(f"""
                res <- metafor::rma(
                    yi = {value_col}, sei = {se_col}, mods = {mods},
                    data = pdf, method = "{method}", test = "{test}"
                )
            """)
            tau2 = float(ro.r("res$tau2")[0])
            i2 = float(ro.r("res$I2")[0])
        else:
            mv_test, mv_dfs = ("t", "contain") if test == "knha" else (test, "residual")
            ro.r(f"""
                res <- metafor::rma.mv(
                    yi = {value_col}, V = {se_col}^2, mods = {mods}, random = {random},
                    data = pdf, method = "{method}", test = "{mv_test}", dfs = "{mv_dfs}"
                )
                # multilevel I^2: heterogeneity share of total variance, by level,
                # with the "typical" sampling variance from the projection matrix
                W <- diag(1 / res$vi); X <- model.matrix(res)
                P <- W - W %*% X %*% solve(t(X) %*% W %*% X) %*% t(X) %*% W
                i2_parts <- 100 * res$sigma2 / (sum(res$sigma2) + (res$k - res$p) / sum(diag(P)))
            """)
            sigma2 = [float(v) for v in ro.r("res$sigma2")]
            names = list(ro.r("res$s.names"))
            i2_parts = [float(v) for v in ro.r("i2_parts")]
            tau2, i2 = sum(sigma2), sum(i2_parts)
            multilevel = {"random": random, "sigma2": sigma2, "sigma2_names": names,
                          "I2_parts": dict(zip(names, i2_parts))}
        coef_df = ro.conversion.rpy2py(ro.r("as.data.frame(coef(summary(res)))"))
        aic = float(ro.r("AIC(res)")[0])
        vcov = np.array(ro.r("as.matrix(res$vb)"))
        vcov_names = list(ro.r("rownames(res$vb)"))

        pred_df = None
        if grid is not None and mods != "~ log_n_params":
            raise ValueError("grid= is only supported for the single default moderator; "
                             "call again without grid for a multi-moderator fit")
        if grid is not None:
            ro.globalenv["newmods"] = ro.FloatVector(np.asarray(grid, dtype=float))
            pred_df = ro.conversion.rpy2py(
                ro.r("as.data.frame(predict(res, newmods = newmods))")
            )
            pred_df = pred_df.rename(columns={
                "ci.lb": "ci_lo", "ci.ub": "ci_hi",
                "pi.lb": "pi_lo", "pi.ub": "pi_hi",
            })
            pred_df["log_n_params"] = np.asarray(grid, dtype=float)

    slope_row = coef_df.loc["log_n_params"]
    intercept_row = coef_df.loc["intrcpt"]
    out = {
        "value_col": value_col, "se_col": se_col, "method": method, "mods": mods,
        "test": test,
        "slope": float(slope_row["estimate"]), "se": float(slope_row["se"]),
        "p": float(slope_row["pval"]),
        "ci_lo": float(slope_row["ci.lb"]), "ci_hi": float(slope_row["ci.ub"]),
        "intercept": float(intercept_row["estimate"]),
        "tau2": tau2, "I2": i2, "AIC": aic, "pred": pred_df,
        "vcov": vcov, "vcov_names": vcov_names,
        # Every fixed effect, not just the size slope, so a fit with an added
        # moderator (`mods="~ log_n_params + x"`) can report that moderator.
        # `df` is the t reference's denominator df, present only under t-based
        # inference; under `dfs="contain"` it is small for a moderator that
        # varies only between the levels of a random effect.
        "coefs": {
            name: {"estimate": float(row["estimate"]), "se": float(row["se"]),
                   "p": float(row["pval"]), "ci_lo": float(row["ci.lb"]),
                   "ci_hi": float(row["ci.ub"]),
                   "df": float(row["df"]) if "df" in coef_df.columns else None}
            for name, row in coef_df.iterrows()
        },
        **multilevel,
    }
    if "log_n_params_sq" in coef_df.index:
        q = coef_df.loc["log_n_params_sq"]
        out |= {"quad": float(q["estimate"]), "quad_se": float(q["se"]),
                "quad_p": float(q["pval"]),
                "quad_ci": (float(q["ci.lb"]), float(q["ci.ub"]))}
    return out
