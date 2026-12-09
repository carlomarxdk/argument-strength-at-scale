from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

from .popqa_loader import PopQALoader, _parse_alias_list

if TYPE_CHECKING:
    from collections.abc import Callable

log = logging.getLogger(__name__)


@dataclass
class PopQAQuadrantLoader(PopQALoader):
    """PopQA loader stratified on a popularity magnitude/asymmetry grid.

    Popularity (`s_pop`, `o_pop`) is power-law distributed, so True rows are
    sampled uniformly across a 2-D grid of quantile bins in log space:

      - `log_gmean` = 0.5 * (log1p(s_pop) + log1p(o_pop)): the magnitude /
        probability lever. Using the geometric mean of the two pops makes
        this axis orthogonal to `asym` below, so equal-per-cell sampling on
        the grid covers the joint (s_pop, o_pop) plane roughly uniformly
        rather than piling onto the diagonal.
      - `asym` = log1p(s_pop) - log1p(o_pop): the asymmetry / nuisance axis.

    For each True row, one False row is built by swapping in a wrong
    `object_1` drawn from the *same* prop while holding `prop`/`object_2`
    fixed (so `o_pop`, and hence the row's position on the grid, is
    reproduced by matching only on `mag_bin`, the single free variable).

    The swap runs an accidental-truth guard (alias-expanded (subj, prop, obj)
    triples) so the swapped-in subject can never coincidentally make the
    statement true.
    """

    k_mag: int = 5
    m_asym: int = 3
    random_seed: int = 723522

    _REQUIRED_COLUMNS: list[str] = field(
        default_factory=lambda: [
            "stmt_id",
            "object_1",
            "object_2",
            "prop",
            "s_pop",
            "o_pop",
            "mean_pop",
            "log_gmean",
            "asym",
            "mag_bin",
            "asym_bin",
            "label",
            "false_type",
            "relevance_class",
        ]
    )

    # ------------------------------------------------------------------
    # Sampling pipeline (computed once, cached for the loader's lifetime)
    # ------------------------------------------------------------------

    @cached_property
    def _full_df(self) -> pd.DataFrame:
        ds = self._dataset["test"]  # pyright: ignore[reportIndexIssue]
        df = cast("pd.DataFrame", ds.to_pandas())  # pyright: ignore[reportCallIssue]
        df = df.rename(columns=self._RENAME_MAP)
        df = df.rename(columns={"subj_pop": "s_pop", "obj_pop": "o_pop"})
        df = df.dropna(subset=["object_1", "object_2", "prop"])

        n_before_pop_filter = len(df)
        df = df[(df["s_pop"] > -1) & (df["o_pop"] > -1)]
        if len(df) < n_before_pop_filter:
            log.debug(
                f"Dropped {n_before_pop_filter - len(df)} row(s) with a sentinel/invalid "
                "popularity value (<= -1, outside log1p's domain)."
            )

        df, mag_edges, asym_edges = self._add_popularity_columns(df)
        realized_k, realized_m = len(mag_edges) - 1, len(asym_edges) - 1

        rng = np.random.default_rng(self.random_seed)

        subjects_by_prop = cast(
            "dict[str, set[str]]", df.groupby("prop")["object_1"].apply(set).to_dict()
        )
        real_triples = self._build_real_triples(df)
        subj_pop_lookup = cast(
            "dict[str, float]",
            df.drop_duplicates(subset="object_1")
            .set_index("object_1")["s_pop"]
            .to_dict(),
        )

        true_df = self._sample_true_grid(df, realized_k, realized_m, rng)

        false_df, n_fallback_within, n_skipped_within = self._build_replacements(
            true_df,
            lambda row: subjects_by_prop[row["prop"]],
            subj_pop_lookup,
            real_triples,
            mag_edges,
            asym_edges,
            rng,
            label="False",
            false_type="within_prop",
            relevance_class="negative",
        )

        full = pd.concat([true_df, false_df], ignore_index=True)
        full["stmt_id"] = [
            self._make_stmt_id(row.object_1, row.object_2, row.prop, row.label)
            for row in full.itertuples(index=False)
        ]
        full["split"] = self._assign_splits(full, rng)
        full = full[[*self._REQUIRED_COLUMNS, "split"]]

        self._log_audit(
            true_df,
            full,
            n_fallback_within,
            n_skipped_within,
        )

        return full.sample(frac=1, random_state=self.random_seed).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Step 1: popularity columns + grid binning
    # ------------------------------------------------------------------

    def _add_popularity_columns(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Add mean/log-geometric-mean/asymmetry popularity columns and bin
        `log_gmean`/`asym` into quantile grids. Computed once on the full
        pool; the returned edges must be reused for every later row (True
        and replacement) rather than re-running `qcut` on a subset."""
        df = df.copy()
        df["mean_pop"] = 0.5 * (df["s_pop"] + df["o_pop"])
        df["log_gmean"] = 0.5 * (np.log1p(df["s_pop"]) + np.log1p(df["o_pop"]))
        df["asym"] = np.log1p(df["s_pop"]) - np.log1p(df["o_pop"])

        mag_labels, mag_edges = pd.qcut(
            df["log_gmean"], self.k_mag, labels=False, retbins=True, duplicates="drop"
        )
        asym_labels, asym_edges = pd.qcut(
            df["asym"], self.m_asym, labels=False, retbins=True, duplicates="drop"
        )
        df["mag_bin"] = mag_labels.astype(int)
        df["asym_bin"] = asym_labels.astype(int)

        realized_k, realized_m = len(mag_edges) - 1, len(asym_edges) - 1
        if realized_k != self.k_mag:
            log.debug(
                f"mag_bin: requested k_mag={self.k_mag} but qcut(duplicates='drop') "
                f"collapsed ties into {realized_k} realized bin(s); proceeding with "
                f"{realized_k}."
            )
        if realized_m != self.m_asym:
            log.debug(
                f"asym_bin: requested m_asym={self.m_asym} but qcut(duplicates='drop') "
                f"collapsed ties into {realized_m} realized bin(s); proceeding with "
                f"{realized_m}."
            )
        return df, mag_edges, asym_edges

    @staticmethod
    def _assign_bins(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """Bin `values` against previously stored quantile edges (never
        re-derives edges from `values` itself). Re-paired True/False
        rows can land outside the True set's original min/max for that axis
        (e.g. an extreme `s_pop` paired with an unrelated `o_pop`), so
        out-of-range values are clipped to the nearest edge bin rather than
        producing NaN."""
        n_bins = len(edges) - 1
        idx = np.searchsorted(edges, values, side="right") - 1
        return np.clip(idx, 0, n_bins - 1)

    # ------------------------------------------------------------------
    # Step 2: lookups built once, up front
    # ------------------------------------------------------------------

    @staticmethod
    def _make_stmt_id(object_1: str, object_2: str, prop: str, label: str) -> str:
        """Deterministic content hash identifying one (subject, prop, object,
        label) statement. Stable across process runs (unlike a row index or a
        set-derived value), so it survives as a join key from this dataframe
        all the way through to run.py's scored TSV output."""
        raw = f"{object_1}\x1f{object_2}\x1f{prop}\x1f{label}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _build_real_triples(df: pd.DataFrame) -> set[tuple[str, str, str]]:
        """Every real (subj, prop, obj) triple, alias-expanded on the object
        side (o_aliases, possible_answers), used to guard against accidental truths."""
        triples: set[tuple[str, str, str]] = set()
        for row in df.itertuples(index=False):
            objs = {row.object_2}
            objs |= set(_parse_alias_list(getattr(row, "o_aliases", None)))
            objs |= set(_parse_alias_list(getattr(row, "possible_answers", None)))
            for o in objs:
                triples.add((row.object_1, row.prop, o))
        return triples

    # ------------------------------------------------------------------
    # Step 3: True rows, equal count per grid cell
    # ------------------------------------------------------------------

    def _sample_true_grid(
        self,
        df: pd.DataFrame,
        realized_k: int,
        realized_m: int,
        rng: np.random.Generator,
    ) -> pd.DataFrame:
        per_cell = self.n_true_target // (realized_k * realized_m)

        parts = []
        shortfalls: dict[tuple[int, int], int] = {}
        for (mag_bin, asym_bin), group in df.groupby(["mag_bin", "asym_bin"]):
            prop_indices = {p: g.index.to_numpy() for p, g in group.groupby("prop")}
            idx = self._spread_sample(prop_indices, per_cell, rng)
            if len(idx) < per_cell:
                shortfalls[(mag_bin, asym_bin)] = per_cell - len(idx)
            if len(idx):
                parts.append(df.loc[idx])

        sampled = pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0].copy()
        sampled["label"] = "True"
        sampled["false_type"] = None
        sampled["relevance_class"] = "positive"

        if shortfalls:
            log.debug(
                f"True grid sampling: {len(shortfalls)} of {realized_k * realized_m} "
                f"cell(s) under-full (target {per_cell}/cell); shortfall by "
                f"(mag_bin, asym_bin): {shortfalls}"
            )
        return sampled

    @staticmethod
    def _spread_sample(
        prop_indices: dict[str, np.ndarray], n: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Round-robin sample up to `n` indices, spread across props rather
        than drawn purely at random (which could concentrate on one prop)."""
        pools = {p: rng.permutation(idx).tolist() for p, idx in prop_indices.items()}
        order = list(pools.keys())
        rng.shuffle(order)
        chosen: list = []
        while len(chosen) < n and any(pools[p] for p in order):
            for p in order:
                if len(chosen) >= n:
                    break
                if pools[p]:
                    chosen.append(pools[p].pop())
        return np.array(chosen)

    # ------------------------------------------------------------------
    # Step 4: within-prop False rows
    # ------------------------------------------------------------------

    def _build_replacements(
        self,
        source_rows: pd.DataFrame,
        candidate_pool_for: Callable[[pd.Series], set[str]],
        subj_pop_lookup: dict[str, float],
        real_triples: set[tuple[str, str, str]],
        mag_edges: np.ndarray,
        asym_edges: np.ndarray,
        rng: np.random.Generator,
        label: str,
        false_type: str,
        relevance_class: str,
    ) -> tuple[pd.DataFrame, int, int]:
        """Build one replacement row per `source_rows` row by swapping in a
        wrong `object_1` from `candidate_pool_for(row)`, matched on the
        source row's `mag_bin` (the only free variable, since `object_2` and
        therefore `o_pop` stay fixed)."""
        rows = []
        n_fallback = 0
        n_skipped = 0

        for _, row in source_rows.iterrows():
            prop = row["prop"]
            obj2 = row["object_2"]
            o_pop = row["o_pop"]
            mag_bin = row["mag_bin"]

            excluded = {row["object_1"]}
            excluded |= set(_parse_alias_list(row.get("s_aliases")))

            pool = candidate_pool_for(row) - excluded
            pool = {c for c in pool if (c, prop, obj2) not in real_triples}
            if not pool:
                n_skipped += 1
                continue

            cand_subjects = np.array(sorted(pool))
            cand_s_pop = np.array(
                [subj_pop_lookup.get(c, np.nan) for c in cand_subjects], dtype=float
            )
            valid = ~np.isnan(cand_s_pop)
            cand_subjects, cand_s_pop = cand_subjects[valid], cand_s_pop[valid]
            if len(cand_subjects) == 0:
                n_skipped += 1
                continue

            cand_log_gmean = 0.5 * (np.log1p(cand_s_pop) + np.log1p(o_pop))
            cand_bins = self._assign_bins(cand_log_gmean, mag_edges)

            same_bin = cand_bins == mag_bin
            used_fallback = False
            if same_bin.any():
                selection_mask = same_bin
            else:
                adjacent = np.isin(cand_bins, [mag_bin - 1, mag_bin + 1])
                if not adjacent.any():
                    n_skipped += 1
                    continue
                used_fallback = True
                selection_mask = adjacent

            matched_subjects = cand_subjects[selection_mask]
            chosen_subj = matched_subjects[rng.integers(len(matched_subjects))]
            chosen_s_pop = subj_pop_lookup[chosen_subj]
            if used_fallback:
                n_fallback += 1

            new_row = row.copy()
            new_row["object_1"] = chosen_subj
            new_row["s_pop"] = chosen_s_pop
            new_row["mean_pop"] = 0.5 * (chosen_s_pop + o_pop)
            new_log_gmean = 0.5 * (np.log1p(chosen_s_pop) + np.log1p(o_pop))
            new_asym = np.log1p(chosen_s_pop) - np.log1p(o_pop)
            new_row["log_gmean"] = new_log_gmean
            new_row["asym"] = new_asym
            new_row["mag_bin"] = int(self._assign_bins(np.array([new_log_gmean]), mag_edges)[0])
            new_row["asym_bin"] = int(self._assign_bins(np.array([new_asym]), asym_edges)[0])
            new_row["label"] = label
            new_row["false_type"] = false_type
            new_row["relevance_class"] = relevance_class
            rows.append(new_row)

        if n_fallback or n_skipped:
            log.debug(
                f"{false_type}: {n_fallback} row(s) used nearest-adjacent mag_bin "
                f"fallback, {n_skipped} row(s) skipped (no valid candidate)."
            )

        result = (
            pd.DataFrame(rows).reset_index(drop=True)
            if rows
            else source_rows.iloc[0:0].copy()
        )
        return result, n_fallback, n_skipped

    # ------------------------------------------------------------------
    # Step 8: audit logging
    # ------------------------------------------------------------------

    def _log_audit(
        self,
        true_df: pd.DataFrame,
        full: pd.DataFrame,
        n_fallback_within: int,
        n_skipped_within: int,
    ) -> None:
        if not log.isEnabledFor(logging.DEBUG):
            return

        log.debug(
            "True-set mag_bin x asym_bin coverage:\n%s",
            pd.crosstab(true_df["mag_bin"], true_df["asym_bin"]),
        )
        log.debug(
            "Full-set mag_bin x asym_bin coverage:\n%s",
            pd.crosstab(full["mag_bin"], full["asym_bin"]),
        )
        for split in sorted(full["split"].unique()):
            split_df = full[full["split"] == split]
            log.debug(
                "split=%s relevance_class x mag_bin:\n%s",
                split,
                pd.crosstab(split_df["relevance_class"], split_df["mag_bin"]),
            )
            log.debug("split=%s s_pop.describe():\n%s", split, split_df["s_pop"].describe())
            log.debug("split=%s o_pop.describe():\n%s", split, split_df["o_pop"].describe())

        log.debug(
            "Replacement fallback/skip totals -- within_prop: %d fallback, %d skipped",
            n_fallback_within,
            n_skipped_within,
        )
