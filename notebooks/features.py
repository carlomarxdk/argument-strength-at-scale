"""Model features for the size-features analysis (`M3-size-features.ipynb`):
derived architectural features (`add_derived_features`) and
Benjamini-Hochberg FDR control (`bh`)."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import false_discovery_control


def add_derived_features(meta: pl.DataFrame) -> pl.DataFrame:
    """Features not in `load_model_meta`: `log_vocab`, `log_D`, and 0/1 casts
    of the flags."""
    return meta.with_columns(
        log_vocab=pl.col("vocab").cast(pl.Float64).log10(),
        log_D=pl.col("D").cast(pl.Float64).log10(),
        tied=pl.col("tied").cast(pl.Float64),
        distilled=pl.col("distilled").cast(pl.Float64),
    )


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values; false discovery rate)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q[ok] = false_discovery_control(p[ok], method="bh")
    return q


# ── between / within split (Mundlak) ────────────────────────────────────────


