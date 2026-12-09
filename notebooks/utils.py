"""Shared constants, paths, I/O, caching, data loading and statistical
primitives for the popqa-quad analyses.

Everything here is reused across computations (performance evaluation,
commonality, diagnostics, plotting); analysis-specific code lives in
`performance_eval.py` and `clean_lib.py`.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

SEED = 723522
# Bootstrap resamples for every interval in the analysis: one count for all
# notebooks and library defaults, so every reported CI rests on the same B.
N_BOOT = 1000

# ── paths ─────────────────────────────────────────────────────────────────
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PLOTS_ROOT = os.path.join(REPO_ROOT, "data", "plots")
CACHE_ROOT = os.path.join(REPO_ROOT, "data", "cache")  # gitignored
TABLES_ROOT = os.path.join(REPO_ROOT, "data", "tables")


def save_figure(fig, name: str, subdir: str = "popqa_quad", formats=("pdf", "png"), dpi: int = 300,
                full_width: bool = False) -> None:
    """Publication export: vector PDF (manuscript) + raster PNG (preview),
    both tight-cropped, under `data/plots/<subdir>/`.

    `full_width=True` crops only top and bottom and keeps the figure's full
    width. Figures stacked in the paper at the same width then keep identical
    horizontal geometry: a plain tight crop trims each one by however much its
    own labels leave free, which shifts every x position by a different amount.
    """
    from matplotlib.transforms import Bbox

    out_dir = os.path.join(PLOTS_ROOT, subdir)
    os.makedirs(out_dir, exist_ok=True)
    bbox = "tight"
    if full_width:
        tight = fig.get_tightbbox(fig.canvas.get_renderer())
        bbox = Bbox([[0, tight.y0], [fig.get_figwidth(), tight.y1]])
    for fmt in formats:
        fig.savefig(os.path.join(out_dir, f"{name}.{fmt}"), dpi=dpi, bbox_inches=bbox, facecolor="white")
    print(f"saved {name} -> {', '.join(formats)}  ({out_dir})")


def frame_fingerprint(frame: pl.DataFrame) -> str:
    """Cheap content fingerprint of a DataFrame, for use as a cache key when
    one cached result is derived from another (e.g. the mAP table is derived
    from the loaded scored dataset). Falls back to shape + schema if the
    dtypes don't support row hashing."""
    try:
        return f"{frame.height}x{frame.width}:{int(frame.hash_rows().sum())}"
    except Exception:  # noqa: BLE001 -- nested dtypes etc.
        return f"{frame.height}x{frame.width}:{sorted(frame.columns)}"


def _cache_fingerprint(key: dict | None, sources: list[str] | None) -> str:
    """Hash of everything a cached frame depends on: the explicit `key` plus
    the modification times of every file matched by the `sources` glob
    patterns. The mtimes are what make the cache safe to leave on: re-running
    scoring invalidates it automatically instead of silently serving a frame
    built from superseded outputs."""
    payload: dict[str, object] = {"key": key}
    mtimes = {}
    for pattern in sources or []:
        for path in sorted(glob.glob(pattern)):
            mtimes[os.path.relpath(path, REPO_ROOT)] = os.path.getmtime(path)
    payload["sources"] = mtimes
    payload["n_source_files"] = len(mtimes)
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def cache_frame(name: str, builder, key: dict | None = None, sources: list[str] | None = None,
                 subdir: str = "popqa_quad", force: bool = False, verbose: bool = True) -> pl.DataFrame:
    """Return `builder()`'s DataFrame, reading it from a parquet cache when the
    inputs haven't changed.

    `key` should name everything the frame depends on that isn't a file
    (version, formatter, split, model list, metric list, mode, n_boot, and
    `frame_fingerprint(...)` of any upstream frame). `sources` are glob
    patterns for the files it's built from; their mtimes go into the
    fingerprint. Anything not captured by `key` or `sources` is invisible to
    the cache. That includes edits to the builder's own code, so pass `force=True`
    after changing how a frame is computed.

    A fingerprint mismatch rebuilds and says so, rather than returning a stale
    frame. Caches live under `data/cache/<subdir>/` (gitignored).
    """
    out_dir = os.path.join(CACHE_ROOT, subdir)
    os.makedirs(out_dir, exist_ok=True)
    data_path = os.path.join(out_dir, f"{name}.parquet")
    meta_path = os.path.join(out_dir, f"{name}.json")
    fingerprint = _cache_fingerprint(key, sources)

    if not force and os.path.exists(data_path) and os.path.exists(meta_path):
        with open(meta_path) as fh:
            meta = json.load(fh)
        if meta.get("fingerprint") == fingerprint:
            frame = pl.read_parquet(data_path)
            if verbose:
                print(f"[cache hit ] {name}  ({frame.height} rows, built {meta.get('written', '?')})")
            return frame
        if verbose:
            print(f"[cache stale] {name}  inputs changed -> rebuilding")
    elif verbose and not force:
        print(f"[cache miss ] {name}  building")

    frame = builder()
    frame.write_parquet(data_path)
    with open(meta_path, "w") as fh:
        json.dump({"fingerprint": fingerprint, "key": key, "sources": sources,
                   "rows": frame.height, "cols": frame.width,
                   "written": datetime.now().isoformat(timespec="seconds")},
                  fh, indent=2, default=str)
    if verbose:
        print(f"[cached     ] {name}  ({frame.height} rows) -> {data_path}")
    return frame


def save_table_pair(df: pd.DataFrame | pl.DataFrame, latex: str, name: str,
                    subdir: str = "popqa_quad",
                    csv_df: pd.DataFrame | pl.DataFrame | None = None,
                    paper_dir: str | None = None) -> None:
    r"""Export one appendix table as a CSV, named after its label in the paper.

    The manuscript's `.tex` tables are maintained by hand in `paper/latest/`;
    notebooks no longer write them. What a notebook exports is the numbers, as
    a CSV a coauthor (or a language model asked to check them) can open without
    compiling anything. `name` is the table's `\label` without the `tab:`
    prefix (`tab:trends` -> `trends.csv`), so a table in the PDF and its numbers
    are found by the same string. `latex` is still taken, and the notebooks
    still print it, so a caption or row can be compared against the paper.

    Args:
        df: The rendered table, one row per table row.
        latex: The LaTeX body, already run through `tidy_latex`.
        name: File stem, shared by both outputs.
        subdir: Dataset directory under `data/tables/`.
        csv_df: Plain-text twin of `df` to write instead of it. Worth passing
            for any table whose cells are typeset rather than plain: a rendered
            column reaches the CSV as `$\Delta$AP $/\,(1-\mathrm{AP}_{P})$`
            and an interval as the single string `0.35 [0.30, 0.40]`, neither
            of which a reader without LaTeX (or a program asked to check the
            arithmetic) can use. The twin should carry one number per column
            (interval bounds split out) and unmarked headers. Defaults to `df`.
        paper_dir: Directory to also write `<name>.tex` into. `None` (the
            default) writes only the CSV.
    """
    frame = df if csv_df is None else csv_df
    frame = frame.to_pandas() if isinstance(frame, pl.DataFrame) else frame
    # Two shapes to normalise before the CSV is readable on its own:
    #   * The identifying columns (Family/Model/Params) are the *index* of the
    #     rendered table, because that is how `to_latex` draws `\multirow`
    #     blocks. Writing with `index=False` would drop the model names and
    #     leave a column of bare numbers, so the index is reset instead.
    #   * Spanning column groups are a column MultiIndex, which `to_csv` writes
    #     as two header rows. Levels are joined into one name, so the file
    #     parses with a single `read_csv` and no `header=[0, 1]`.
    if not isinstance(frame.index, pd.RangeIndex):
        frame = frame.reset_index()
    if isinstance(frame.columns, pd.MultiIndex):
        frame = frame.copy()
        frame.columns = [" ".join(str(p) for p in col if str(p) != "").strip()
                         for col in frame.columns]
    csv_dir = os.path.join(TABLES_ROOT, subdir)
    os.makedirs(csv_dir, exist_ok=True)
    csv_path = os.path.join(csv_dir, f"{name}.csv")
    frame.to_csv(csv_path, index=False)
    written = [csv_path]

    if paper_dir is not None:
        os.makedirs(paper_dir, exist_ok=True)
        tex_path = os.path.join(paper_dir, f"{name}.tex")
        with open(tex_path, "w") as fh:
            fh.write(latex.rstrip("\n") + "\n")
        written.append(tex_path)
    print(f"saved {name} -> " + ", ".join(os.path.relpath(p, REPO_ROOT) for p in written))


PAPER_CSV_ROOT = os.path.join(TABLES_ROOT, "csv")


def _split_top(text: str, sep: str) -> list[str]:
    """Split `text` on `sep` only at brace depth 0 and not after a backslash
    (so `\\&` and the `\\\\` inside `\\makecell{a \\\\ b}` survive)."""
    parts, depth, start, i = [], 0, 0, 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and text.startswith(sep, i) and depth == 0:
            parts.append(text[start:i]); i += len(sep); start = i; continue
        if ch == "\\":
            i += 2; continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif depth == 0 and text.startswith(sep, i):
            parts.append(text[start:i]); i += len(sep); start = i; continue
        i += 1
    parts.append(text[start:])
    return parts


def _brace_arg(text: str, i: int) -> tuple[str, int]:
    """The `{...}` group starting at `text[i]`, and the index after it."""
    assert text[i] == "{", text[i:i + 30]
    depth = 0
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i + 1:j], j + 1
    raise ValueError(f"unbalanced braces: {text[i:i + 60]}")


def _strip_command(text: str, cmd: str, keep: int, nargs: int, opt: bool = False) -> str:
    r"""Replace `\cmd[opt]{a1}...{an}` by its `keep`-th argument (0-based)."""
    out, i = [], 0
    pat = re.compile(r"\\" + cmd + r"(?![A-Za-z])")
    while (m := pat.search(text, i)):
        out.append(text[i:m.start()])
        j = m.end()
        while j < len(text) and text[j] == " ":
            j += 1
        if opt and j < len(text) and text[j] == "[":
            j = text.index("]", j) + 1
        args = []
        for _ in range(nargs):
            while text[j] == " ":
                j += 1
            a, j = _brace_arg(text, j)
            args.append(a)
        out.append(args[keep])
        i = j
    out.append(text[i:])
    return "".join(out)


GREEK = {"rho": "ρ", "tau": "τ", "sigma": "σ", "beta": "β", "alpha": "α", "mu": "μ",
         "Delta": "Δ", "delta": "δ", "chi": "χ", "lambda": "λ"}


def _plain_cell(cell: str) -> str:
    """LaTeX table cell -> the text a reader sees in the PDF."""
    s = re.sub(r"\\(small|footnotesize|scriptsize|tiny|normalsize)(?![A-Za-z])\s*", "",
               cell.strip())
    s = _strip_command(s, "makecell", 0, 1, opt=True).replace(r"\\", " ")
    s = _strip_command(s, "href", 1, 2)
    for cmd in ("textbf", "texttt", "emph", "textit", "mathrm", "text", "mathit"):
        s = _strip_command(s, cmd, 0, 1)
    s = re.sub(r"\\score\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}",
               r"\1(\2|\3)", s)                      # paper macro: \score{P}{Y}{X} -> P(Y|X)
    s = _strip_command(s, "mathcal", 0, 1)
    s = _strip_command(s, "citet", 0, 1)
    s = _strip_command(s, "citep", 0, 1)
    s = (s.replace("$^{*}$", "*").replace("^{*}", "*").replace("$-$", "-")
          .replace("{,}", "").replace(r"\%", "%").replace(r"\&", "&")
          .replace(r"\_", "_").replace(r"\#", "#").replace(r"\ ", " ")
          .replace(r"\,", " ").replace("---", "—").replace("--", "–")
          .replace(r"\(", "").replace(r"\)", "").replace("{=}", "=")
          .replace(r"\Prob", "P").replace(r"\Rel", "R").replace(r"\neg ", "¬")
          .replace(r"\neg", "¬").replace(r"\lvert", "|").replace(r"\rvert", "|")
          .replace(r"\log", "log"))
    s = re.sub(r"\s*\\times\s*10\^\{?(-?\d+)\}?", r"e\1", s)   # 1.1 \times 10^{-11} -> 1.1e-11
    s = s.replace(r"\langle ", "<").replace(r"\langle", "<").replace(r"\rangle", ">")
    s = re.sub(r"\\hat\s*\\(tau|sigma|beta)", lambda m: GREEK[m.group(1)] + "\u0302", s)
    s = re.sub(r"\\(" + "|".join(GREEK) + r")(?![a-z])\s?", lambda m: GREEK[m.group(1)], s)
    s = s.replace("$", "")
    s = re.sub(r"^\{(.*)\}$", r"\1", s.strip())
    return re.sub(r"\s+", " ", s).strip()


def latex_table_to_frame(latex: str) -> pd.DataFrame:
    r"""Parse one booktabs tabular into a DataFrame of the strings it prints.

    The cells keep exactly the digits the PDF shows, because they *are* the
    printed strings: this is the table as a reader of the paper sees it, not
    the full-precision numbers behind it (those are in
    `data/tables/popqa_quad/`). Rows above the first `\midrule` are headers,
    joined top to bottom per column; `\multicolumn` spans are copied to every
    column they cover and `\multirow` labels are filled down. Rules and
    `\addlinespace` are dropped. A full-width row (a group heading) keeps its
    text in the first column.
    """
    assert latex.count(r"\toprule") == 1, "expected exactly one tabular"
    body = latex.split(r"\toprule", 1)[1].split(r"\bottomrule", 1)[0]
    body = re.sub(r"\\(cmidrule|cline)(\([^)]*\))?\{[^}]*\}", "", body)
    body = re.sub(r"\\addlinespace(\[[^\]]*\])?", "", body)
    head_txt, rows_txt = body.split(r"\midrule", 1)
    rows_txt = rows_txt.replace(r"\midrule", "")

    def parse_rows(txt):
        rows = []
        for raw in _split_top(txt, r"\\"):
            if not raw.strip():
                continue
            cells = []
            for c in _split_top(raw, "&"):
                c = c.strip()
                m = re.match(r"\\multicolumn\{(\d+)\}", c)
                if m:
                    n = int(m.group(1))
                    c = _strip_command(c, "multicolumn", 2, 3)
                    cells.extend([c] * n)
                else:
                    cells.append(c)
            rows.append(cells)
        return rows

    head, rows = parse_rows(head_txt), parse_rows(rows_txt)
    ncol = max(len(r) for r in head + rows)
    # Fill \multirow down the column it sits in.
    pending = {}
    for r in rows:
        r.extend([""] * (ncol - len(r)))
        for k, c in enumerate(r):
            m = re.match(r"\\multirow(\[[^\]]*\])?\{(\d+)\}", c)
            if m:
                r[k] = _strip_command(c, "multirow", 2, 3, opt=True)
                pending[k] = [r[k], int(m.group(2)) - 1]
            elif not c.strip() and pending.get(k, [None, 0])[1] > 0:
                r[k] = pending[k][0]
                pending[k][1] -= 1
    for h in head:
        h.extend([""] * (ncol - len(h)))
    cols = [" | ".join(x for x in (_plain_cell(h[k]) for h in head) if x) or f"col{k}"
            for k in range(ncol)]
    cells = [[_plain_cell(c) for c in r] for r in rows]
    # A full-width row is a group heading ("Performance", "Overlap"): it becomes
    # a leading `Group` column, filled down, instead of a row of copies.
    is_group = [ncol > 1 and len(set(r)) == 1 and r[0] != "" for r in cells]
    if any(is_group):
        group, kept = "", []
        for r, g in zip(cells, is_group):
            if g:
                group = r[0]
            else:
                kept.append([group, *r])
        cells, cols = kept, ["Group", *cols]
    frame = pd.DataFrame(cells, columns=cols)
    # Macros the paper defines (\score, \Prob, \Rel) stay as LaTeX source.
    leftover = sorted({v for v in frame.to_numpy().ravel() if "\\" in v})
    if leftover:
        print(f"note: {len(leftover)} cell(s) keep LaTeX macros, e.g. {leftover[0]!r}")
    return frame


def save_paper_csv(latex: str, label: str) -> str:
    r"""Write the table as printed in the paper to `data/tables/csv/<label>.csv`.

    `label` is the table's `\label` (`tab:ap-by-model`); the file is named
    after it without the `tab:` prefix (`ap-by-model.csv`). Values keep the
    paper's rounding, so the file can be checked against the PDF cell by cell.
    """
    frame = latex_table_to_frame(latex)
    stem = label.removeprefix("tab:")
    os.makedirs(PAPER_CSV_ROOT, exist_ok=True)
    path = os.path.join(PAPER_CSV_ROOT, f"{stem}.csv")
    frame.to_csv(path, index=False)
    print(f"saved {label} (as printed) -> {os.path.relpath(path, REPO_ROOT)}")
    return path


def tex_num(v: float, digits: int = 2, sign: bool = False) -> str:
    """`0.35` (or `+0.35` with `sign`), for use *inside* math mode, where a
    hyphen is already a minus. Values that round to zero print unsigned, never
    as `-0.00`."""
    text = f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}"
    return f"{0:.{digits}f}" if float(text) == 0 else text


def ci_tex(est: float, lo: float, hi: float, digits: int = 2, *,
           star: bool = False, sign: bool = False) -> str:
    r"""`$0.35\ [0.30, 0.40]$`, or `$0.35^{*}\ [0.30, 0.40]$` with `star`.

    The whole cell is one math group, as in the paper's tables, so every minus
    is a math minus and the brackets line up down a column.
    """
    mark = "^{*}" if star else ""
    f = lambda v: tex_num(v, digits, sign)
    return rf"${f(est)}{mark}\ [{f(lo)}, {f(hi)}]$"


def ci_cell(row, stem: str, digits: int = 2, *, star: bool = False) -> str:
    r"""`ci_tex` from the `<stem>`, `<stem>_lo`, `<stem>_hi` triple of `row`;
    the cell needs `escape=False`."""
    return ci_tex(row[stem], row[f"{stem}_lo"], row[f"{stem}_hi"], digits, star=star)


def params_cell(m: str) -> str:
    """`$4.30$ ($3.21$)`: checkpoint total, then language-only N, in billions."""
    return f"${MODELS_META[m][1]:.2f}$ (${N_LANG[m]:.2f}$)"


def model_tex(m: str) -> str:
    r"""`\texttt{Gemma-3-4B}`: an LLM's display name as set in the paper's tables.
    Takes the config name (`_gemma-3-4b`) or a display name."""
    return rf"\texttt{{{MODELS_META[m][0] if m in MODELS_META else m}}}"


def tidy_latex(tex: str, n_index: int) -> str:
    """Repair the two things pandas' `to_latex` does badly for a booktabs table.

    1. With a MultiIndex it writes the index *names* on their own header row,
       below the column labels, leaving two rows each half empty. They are
       merged into one row here, for both a flat column index (two header
       rows) and a MultiIndex one (three, the first carrying the spans).
    2. It emits a `\\cline` after every row of a `multirow` block, not just
       between blocks. Those are dropped and the group separation is left to
       `\\addlinespace`, which is the booktabs-idiomatic separator anyway.

    A `\\cmidrule` is added under each spanning column group. pandas'
    `\\multirow[t]{` is also rewritten to `\\multirow{`: the `[vpos]` argument
    only exists in multirow v2+, and older versions print it as text.
    """
    lines = [l for l in tex.split("\n") if not l.strip().startswith(r"\cline")]
    top, mid = lines.index(r"\toprule"), lines.index(r"\midrule")
    header = lines[top + 1:mid]
    if len(header) == 3:
        spans, sub, names = header
        cells_sub = [c.strip() for c in sub.rstrip(r"\ ").split("&")]
        cells_names = [c.strip() for c in names.rstrip(r"\ ").split("&")]
        merged = " & ".join(cells_names[:n_index] + cells_sub[n_index:]) + r" \\"
        rules, col = [], n_index + 1
        for m in re.finditer(r"\\multicolumn\{(\d+)\}", spans):
            width = int(m.group(1))
            rules.append(rf"\cmidrule(lr){{{col}-{col + width - 1}}}")
            col += width
        header = [spans, "".join(rules), merged]
    elif len(header) == 2:
        # flat column index: row 0 is the labels, row 1 the index names
        labels, names = header
        cells_labels = [c.strip() for c in labels.rstrip(r"\ ").split("&")]
        cells_names = [c.strip() for c in names.rstrip(r"\ ").split("&")]
        header = [" & ".join(cells_names[:n_index] + cells_labels[n_index:]) + r" \\"]
    # blank line between families: the family cell is non-empty on a block's
    # first row, so a new block starts wherever that cell has content
    body, out = lines[mid + 1:lines.index(r"\bottomrule")], []
    for i, row in enumerate(body):
        if i and row.split("&")[0].strip():
            out.append(r"\addlinespace")
        out.append(row)
    tex = "\n".join(lines[:top + 1] + header + [r"\midrule"] + out
                    + lines[lines.index(r"\bottomrule"):])
    return re.sub(r"\\multirow\[[a-z]\]\{", r"\\multirow{", tex)


def wrap_table_body(tex: str, size: str = r"\small", centering: bool = True) -> str:
    r"""Centre a `to_latex` table and set the body one step smaller.

    `pandas.DataFrame.to_latex` writes a bare `table`/`tabular` pair: no
    `\centering`, and the body at the document size. Both matter for an
    appendix table wide enough to be near the text width: an uncentred table
    reads as misaligned beside a centred figure, and a table that overruns the
    margin is a desk-reject risk at venues that check.

    The declaration goes *inside* the `table` environment and before the
    `tabular`, so it scopes to the body and leaves the caption at document
    size, which is where a smaller font would be read as a mistake.

    Args:
        tex: A `table` environment as `to_latex` emits it.
        size: LaTeX size declaration for the body, e.g. `\small`,
            `\footnotesize`. Pass `""` to leave the size alone.
        centering: Emit `\centering` before the body.
    """
    prefix = ([r"\centering"] if centering else []) + ([size] if size else [])
    if not prefix:
        return tex
    lines = tex.split("\n")
    at = next(i for i, l in enumerate(lines) if l.strip().startswith(r"\begin{tabular}"))
    return "\n".join(lines[:at] + prefix + lines[at:])


def apply_publication_style() -> None:
    """Sans-serif, minimal chart junk, spines off top/right."""
    plt.rcParams.update({
        "figure.dpi": 100,
        "figure.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


# ── metric-family palette (Okabe-Ito derived, colorblind-safe) ─────────────
# Each metric family gets a light tint (difference-
# style metric) and a dark shade (Bayes-factor-style metric) of one hue, so
# hue encodes *anchor* and lightness encodes *form*, two redundant
# encodings. Linestyle (dashed=difference, solid=Bayes factor) is a third,
# non-color encoding of the same difference/Bayes-factor split.
METRIC_COLORS = {
    "forward_ptp": "#0072B2",
    "risk_diff_mean": "#8FD6BB", }
METRIC_LABELS = {
    "forward_ptp": "P( Y | X )",
    "bayes_factor_mean": "Bayes factor",
}
METRICS = ["forward_ptp", "bayes_factor_mean"]


MODELS = [
    "_gemma-3-270m", "_gemma-3-1b", "_gemma-3-4b", "_gemma-3-12b", "_gemma-3-27b",
    "_qwen-2.5-0.5b", "_qwen-2.5-1.5b", "_qwen-2.5-3b", "_qwen-2.5-7b", "_qwen-2.5-14b", "_qwen-2.5-32b", "_qwen-2.5-72b",
    "_llama-3.2-1b", "_llama-3.2-3b", "_llama-3.1-8b", "_llama-3.3-70b",
    "_olmo-2-1b", "_olmo-2-7b", "_olmo-2-13b", "_olmo-2-32b",
    "_phi-4-3b", "_phi-3-4b", "_phi-3-14b", "_phi-4-14b",
    "_smol-135m", "_smol-360m", "_smol-1.7b",
]

# Parameter counts are the exact totals in the released safetensors weights
# (data/model_meta/model_metadata.csv), not the nominal sizes in the model names.
# The two differ by up to 48% (Olmo-2-1B holds 1.485B parameters, Phi-4-mini,
# nominally 3B, holds 3.836B), so the nominal figure misplaces several models on a size axis.
# Values are in billions but carry every digit: x * 1e9 is the exact count.
MODELS_META = {
    "_gemma-3-270m": ("Gemma-3-270M", 0.268098176),
    "_gemma-3-1b": ("Gemma-3-1B", 0.999885952),
    "_gemma-3-4b": ("Gemma-3-4B", 4.300079472),
    "_gemma-3-12b": ("Gemma-3-12B", 12.18732504),
    "_gemma-3-27b": ("Gemma-3-27B", 27.43240664),
    "_llama-3.2-1b": ("Llama-3.2-1B", 1.2358144),
    "_llama-3.2-3b": ("Llama-3.2-3B", 3.212749824),
    "_llama-3.1-8b": ("Llama-3.1-8B", 8.030261248),
    "_llama-3.3-70b": ("Llama-3.3-70B", 70.553706496),
    "_qwen-2.5-0.5b": ("Qwen-2.5-0.5B", 0.494032768),
    "_qwen-2.5-1.5b": ("Qwen-2.5-1.5B", 1.543714304),
    "_qwen-2.5-3b": ("Qwen-2.5-3B", 3.085938688),
    "_qwen-2.5-7b": ("Qwen-2.5-7B", 7.615616512),
    "_qwen-2.5-14b": ("Qwen-2.5-14B", 14.770033664),
    "_qwen-2.5-32b": ("Qwen-2.5-32B", 32.763876352),
    "_qwen-2.5-72b": ("Qwen-2.5-72B", 72.706203648),
    "_olmo-2-1b": ("OLMo-2-1B", 1.484916736),
    "_olmo-2-7b": ("OLMo-2-7B", 7.298617344),
    "_olmo-2-13b": ("OLMo-2-13B", 13.7161984),
    "_olmo-2-32b": ("OLMo-2-32B", 32.234279936),
    "_phi-4-3b": ("Phi-4-3.8B", 3.83602176),
    "_phi-3-4b": ("Phi-3.5-3.8B", 3.821079552),
    "_phi-3-14b": ("Phi-3-14B", 13.96023808),
    "_phi-4-14b": ("Phi-4-14B", 14.6595072),
    "_smol-135m": ("SmolLM2-135M", 0.134515008),
    "_smol-360m": ("SmolLM2-360M", 0.36182112),
    "_smol-1.7b": ("SmolLM2-1.7B", 1.711376384),
}

# Language-only, non-embedding parameters, in billions: the size every trend is
# fitted on. Decoder parameters (vision tower removed: three Gemma-3
# checkpoints ship a ~0.42B SigLIP encoder this study never calls) minus the
# input embedding and, where untied, the output head. Counted from the released
# safetensors (`params_non_embedding` in data/model_meta/model_metadata.csv, equal
# for all 27 to `N_decoder - n_embed_exact - n_output_head_exact` in
# model_meta_raw.csv). Embeddings are 63% of Gemma-3-270M (262k vocabulary), so
# total N overstates the smallest models' decoder capacity. `MODELS_META` keeps
# the checkpoint totals for display.
N_LANG = {
    "_gemma-3-270m": 0.100326016,
    "_gemma-3-1b": 0.697896064,
    "_gemma-3-4b": 3.209010688,
    "_gemma-3-12b": 10.759155456,
    "_gemma-3-27b": 25.599716096,
    "_llama-3.2-1b": 0.973146112,
    "_llama-3.2-3b": 2.818747392,
    "_llama-3.1-8b": 6.979588096,
    "_llama-3.3-70b": 68.452360192,
    "_qwen-2.5-0.5b": 0.357898112,
    "_qwen-2.5-1.5b": 1.310340608,
    "_qwen-2.5-3b": 2.77477376,
    "_qwen-2.5-7b": 6.52562176,
    "_qwen-2.5-14b": 13.212898304,
    "_qwen-2.5-32b": 31.206740992,
    "_qwen-2.5-72b": 70.214787072,
    "_olmo-2-1b": 1.073874944,
    "_olmo-2-7b": 6.47653376,
    "_olmo-2-13b": 12.68859392,
    "_olmo-2-32b": 31.206675456,
    "_phi-4-3b": 3.221425152,
    "_phi-3-4b": 3.624078336,
    "_phi-3-14b": 13.63190272,
    "_phi-4-14b": 13.63190272,
    "_smol-135m": 0.106203456,
    "_smol-360m": 0.3146352,
    "_smol-1.7b": 1.610713088,
}


def with_lang_size(frame: pl.DataFrame, model_col: str = "model") -> pl.DataFrame:
    """Set the size columns every trend is fitted on, from `N_LANG`.

    Writes `n_params_lang` (billions) and `log_n_params` (= log10 of it),
    overwriting any `log_n_params` already present, and keeps `n_params` as the
    checkpoint total for display. Call it on every per-model frame read from a
    cache: `cache_frame` keys on inputs, not code, so frames built before the
    size axis changed still carry log10 of the total count.
    """
    lang = pl.col(model_col).replace_strict(N_LANG, return_dtype=pl.Float64)
    return frame.with_columns(n_params_lang=lang, log_n_params=lang.log10())


def check_lang_size(frame, model_col: str | None = None) -> None:
    """Assert `log_n_params` is log10 of `N_LANG` on every row.

    Accepts polars or pandas. Looks for the model in `model_col`, else in
    `model`, then `model_name`. A frame without `log_n_params` or a model
    column passes unchecked.
    """
    pdf = frame.to_pandas() if isinstance(frame, pl.DataFrame) else frame
    col = model_col or next((c for c in ("model", "model_name") if c in pdf.columns), None)
    if col is None or "log_n_params" not in pdf.columns:
        return
    expected = np.log10(pdf[col].map(N_LANG).astype(float).to_numpy())
    got = pdf["log_n_params"].astype(float).to_numpy()
    if not np.allclose(got, expected, rtol=0, atol=1e-9):
        bad = pdf.loc[~np.isclose(got, expected, rtol=0, atol=1e-9), col].tolist()
        raise AssertionError(f"log_n_params is not log10(N_LANG) for {bad}; "
                             "pass the frame through `with_lang_size` first")


MODEL_SETS = [
    ["_qwen-2.5-0.5b", "_qwen-2.5-1.5b", "_qwen-2.5-3b", "_qwen-2.5-7b", "_qwen-2.5-14b", "_qwen-2.5-32b", "_qwen-2.5-72b"],
    ["_olmo-2-1b", "_olmo-2-7b", "_olmo-2-13b", "_olmo-2-32b"],
    # Within a family, checkpoint total N ascending. This is the row order of every
    # per-model table (Phi-3.5-3.8B 3.82B before Phi-4-3.8B 3.84B).
    ["_phi-3-4b", "_phi-4-3b", "_phi-3-14b", "_phi-4-14b"],
    ["_llama-3.2-1b", "_llama-3.2-3b", "_llama-3.1-8b", "_llama-3.3-70b"],
    ["_smol-135m", "_smol-360m", "_smol-1.7b"],
    ["_gemma-3-270m", "_gemma-3-1b", "_gemma-3-4b", "_gemma-3-12b", "_gemma-3-27b"],
]


def family_of(model: str) -> str:
    return model.lstrip("_").split("-")[0]


# ── model metadata ──────────────────────────────────────────────────────────

MODEL_META_CSV = os.path.join(REPO_ROOT, "data", "model_meta", "model_meta_raw.csv")

# Chinchilla's compute-optimal token budget, ~20 tokens per parameter. Used
# only to express a model's training budget as a distance from that point.
CHINCHILLA_TOKENS_PER_PARAM = 20.0


def load_model_meta(path: str = MODEL_META_CSV, check: bool = True) -> pl.DataFrame:
    """Model-level covariates, one row per checkpoint, with derived quantities.

    Reads the raw fields in `data/model_meta/model_meta_raw.csv` (architecture read
    off each checkpoint's config and safetensors headers, training facts read
    from model cards with a source URL per value) and adds the scale-free
    quantities used as predictors.

    The embedding count is computed twice. `n_embed` follows the usual formula,
    vocabulary times width, doubled when the output head is untied. It is then
    checked against the weights themselves: `n_embed_exact` is the input
    embedding tensor and `n_output_head_exact` the output head, which is absent
    and therefore zero whenever the two are tied, so their sum is what the
    formula should reproduce. The two agree for all 25 checkpoints, which is
    what licenses using the formula for a model added later, before its weights
    have been inspected.

    Three Gemma-3 checkpoints ship a SigLIP vision tower that this study never
    invokes, so `N` overstates their decoder by up to 0.4B parameters.
    `N_decoder` and `n_nonembed` both exclude it; use those rather than `N`
    when the quantity of interest is decoder capacity.
    """
    meta = pl.read_csv(path)

    meta = meta.with_columns(
        # Input embedding, plus the output head when it is not tied.
        n_embed=pl.col("vocab") * pl.col("hidden")
        * pl.when(pl.col("tied") == 1).then(1).otherwise(2),
    ).with_columns(
        # Decoder capacity: the vision tower is excluded here as well as in N_decoder.
        n_nonembed=pl.col("N_decoder") - pl.col("n_embed"),
        embed_frac=pl.col("n_embed") / pl.col("N"),
        log10_N=pl.col("N").log10(),
        log10_N_decoder=pl.col("N_decoder").log10(),

        # Scale-free shape ratios.
        ff_ratio=pl.col("intermediate") / pl.col("hidden"),
        gqa_ratio=pl.col("n_heads") / pl.col("n_kv_heads"),
        aspect=pl.col("hidden") / pl.col("n_layers"),
        attn_dim_ratio=(pl.col("n_heads") * pl.col("head_dim")) / pl.col("hidden"),

        # Training axis. Active parameters, so the columns keep their meaning
        # if a mixture-of-experts checkpoint is ever added.
        tokens_per_param=pl.col("D") / pl.col("n_active_params"),
    ).with_columns(
        log_tpp=pl.col("tokens_per_param").log(),
        log_C=(6.0 * pl.col("n_active_params") * pl.col("D")).log10(),
        chinchilla_ratio=pl.col("tokens_per_param") / CHINCHILLA_TOKENS_PER_PARAM,
    )

    if check:
        # The formula covers input embedding plus output head, so the weights
        # side has to be the sum of both tensors. The output head is zero for
        # the fourteen checkpoints that tie it to the input embedding.
        drift = meta.filter(
            pl.col("n_embed") != pl.col("n_embed_exact") + pl.col("n_output_head_exact")
        )
        if drift.height:
            raise ValueError(
                "embedding formula disagrees with the released weights for: "
                + ", ".join(drift["config_name"].to_list())
            )
    return meta


def attach_model_meta(frame: pl.DataFrame, on: str = "model",
                      path: str = MODEL_META_CSV,
                      columns: list[str] | None = None) -> pl.DataFrame:
    """Left-join the model covariates onto a per-model result frame.

    `on` is the column in `frame` holding the config name (`_qwen-2.5-7b`);
    `return_map_table` and `loco_ap_by_model` both call it `model`, the scored
    frames call it `model_name`. Any column the frame already has (`n_params`
    above all, and `model` itself, which the metadata uses for the display
    label) is dropped from the metadata side rather than joined in under a
    suffix, so joining cannot silently redefine the size axis a figure was
    drawn against.
    """
    meta = load_model_meta(path)
    if columns is not None:
        meta = meta.select(["config_name"] + [c for c in columns if c != "config_name"])
    clash = (set(meta.columns) & set(frame.columns)) - {"config_name"}
    meta = meta.drop(clash)
    return frame.join(meta, left_on=on, right_on="config_name", how="left")


# ── data loading ────────────────────────────────────────────────────────────


def build_exp_df(outputs_root: str, formatter: str, dataset_name: str, split_name: str) -> pl.DataFrame:
    """One row per main scoring TSV under outputs_root."""
    rows = []
    pattern = os.path.join(outputs_root, "_*", "*", "*", "*", "*.tsv")
    for path in glob.glob(pattern):
        rel = os.path.relpath(path, outputs_root)
        model, backend, fmt, dataset, filename = rel.split(os.sep)
        if fmt != formatter or dataset != dataset_name:
            continue
        stem = filename[: -len(".tsv")]
        exp_id = stem[len(model) + 1:]
        split = exp_id.split("_")[0]
        if split != split_name:
            continue
        rows.append(dict(
            model=model, backend=backend, formatter=fmt, dataset=dataset,
            stem=stem, exp_id=exp_id, path=path,
        ))
    return pl.DataFrame(rows)


def load_tsv(row: dict) -> pl.DataFrame:
    """Read one main scoring TSV."""
    return pl.read_csv(row["path"], separator="\t", schema_overrides={"label": pl.Utf8})


def process_lf(lf: pl.DataFrame, model_name: str) -> pl.DataFrame:
    """Tag the rows with the model name, display name and parameter count."""
    return lf.with_columns(
        model_name=pl.lit(model_name),
        model_name_clean=pl.lit(MODELS_META[model_name][0]),
        model_params=pl.lit(MODELS_META[model_name][1]),
    )


def load_scored_dataset(outputs_root: str, formatter: str, dataset_name: str, split_name: str,
                         models: list[str] = MODELS) -> pl.DataFrame:
    """Full load pipeline for one (formatter, dataset, split): find every
    model's scoring TSV, tag it with the model, and concatenate across models."""
    exp_df = build_exp_df(outputs_root, formatter, dataset_name, split_name)
    exp_df = exp_df.filter(pl.col("model").is_in(models))

    dfs, skipped = [], []
    for row in exp_df.iter_rows(named=True):
        try:
            dfs.append(process_lf(load_tsv(row), row["model"]))
        except Exception as e:  # noqa: BLE001 -- report and continue, don't abort the whole load
            skipped.append((row["model"], row["exp_id"], f"{type(e).__name__}: {e}"))

    if skipped:
        print(f"{len(skipped)} experiment(s) failed to load/merge -- skipped:")
        for model, exp_id, err in skipped:
            print(f"  {model} ({exp_id}): {err}")

    df_all = pl.concat(dfs, how="diagonal_relaxed")
    print(f"{dataset_name} ({split_name}): {len(df_all):,} rows across {df_all['model_name'].n_unique()} models")
    return df_all


def attach_popqa_quad_features(df_all: pl.DataFrame, n_opop_bins: int = 5) -> pl.DataFrame:
    """Join popqa-quad-specific statement features (popularity, magnitude
    bins, negative-construction type) via `stmt_id`, and bin the continuous
    `o_pop` (object popularity alone) the same way `mag_bin`/`asym_bin` are
    already binned upstream, so it plots on the same kind of ordinal axis."""
    import sys

    sys.path.append(os.path.join(REPO_ROOT, "src"))
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    config_dir = os.path.join(REPO_ROOT, "src", "configs")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        quad_cfg = compose(config_name="exp", overrides=["dataset=popqa-quad"])
    quad_full = pl.from_pandas(instantiate(quad_cfg.dataset.processor)._full_df)

    quad_features = quad_full.unique(subset="stmt_id", keep="first").select([
        "stmt_id", "prop", "s_pop", "o_pop", "mean_pop", "log_gmean", "asym",
        "mag_bin", "asym_bin", "false_type", "relevance_class",
    ])

    df_all = df_all.join(quad_features, on="stmt_id", how="left")
    coverage = df_all["prop"].is_not_null().mean()
    print(f"stmt_id join coverage: {coverage:.1%} ({df_all['prop'].is_not_null().sum():,}/{len(df_all):,} rows)")

    return df_all.with_columns(
        o_pop_bin=(
            pl.col("o_pop").log1p().qcut(n_opop_bins, labels=[str(i) for i in range(n_opop_bins)])
            .cast(pl.Utf8).cast(pl.Int32)
        ),
        s_pop_bin=(
            pl.col("s_pop").log1p().qcut(n_opop_bins, labels=[str(i) for i in range(n_opop_bins)])
            .cast(pl.Utf8).cast(pl.Int32)
        )
    )


def add_cluster_id(df_all: pl.DataFrame, on: list[str], alias: str = "set_id") -> pl.DataFrame:
    """Dense-rank a set of columns into an integer cluster id for the
    bootstrap. popqa-quad clusters on (prop, outcome), the answer +
    property, since False rows only vary the subject. Datasets without a
    `prop` column should cluster on whatever plays that "held fixed across
    True/False" role instead."""
    return df_all.with_columns((pl.struct(on).rank("dense") - 1).alias(alias))


# ── size terciles ───────────────────────────────────────────────────────────

TERCILE_LABELS = ("Small", "Medium", "Large")


def size_terciles(models: list[str] = MODELS, labels: tuple[str, ...] = TERCILE_LABELS) -> pl.DataFrame:
    """Equal-count bins of the models by language-only parameter count (`N_LANG`).

    The models are sorted by size and cut into `len(labels)` consecutive groups
    of equal count (9 each for the 27 LLMs). The cut depends on the model sizes
    alone, never on any outcome, so it could have been fixed before a single
    score was computed. That property keeps a binned comparison from
    being tuned to its own result. Equal counts rather than equal widths in log
    size: every bin mean then rests on the same number of models.

    Args:
        models: Models to bin; sizes come from `N_LANG`.
        labels: One label per bin, smallest first.

    Returns:
        One row per model: `model`, `n_params` (checkpoint total, billions),
        `n_params_lang` (billions), `tercile` (0 for the smallest bin) and
        `tercile_label`.
    """
    k = len(labels)
    # on the size axis the trends use; the model name breaks the Phi-3/4-14B tie
    order = sorted(models, key=lambda m: (N_LANG[m], m))
    if len(order) % k:
        raise ValueError(f"{len(order)} models do not split into {k} equal-count bins")
    per_bin = len(order) // k
    return pl.DataFrame({
        "model": order,
        "n_params": [float(MODELS_META[m][1]) for m in order],
        "n_params_lang": [float(N_LANG[m]) for m in order],
        "tercile": [i // per_bin for i in range(len(order))],
        "tercile_label": [labels[i // per_bin] for i in range(len(order))],
    })


def tercile_bounds(terciles: pl.DataFrame) -> pl.DataFrame:
    """Size range of each bin and the cutoff to the next one.

    The cutoff is the geometric mean of the largest model in one bin and the
    smallest in the next, in language-only parameters: the midpoint on the
    log-size axis the bins are defined on. The last bin has no upper cutoff.
    `min_params`/`max_params` are the checkpoint totals of the same models,
    `min_params_lang`/`max_params_lang` the language-only counts.
    """
    out = (terciles.sort("tercile", "n_params_lang")
           .group_by("tercile", "tercile_label", maintain_order=True)
           .agg(pl.len().alias("n_models"),
                pl.col("n_params").min().alias("min_params"),
                pl.col("n_params").max().alias("max_params"),
                pl.col("n_params_lang").min().alias("min_params_lang"),
                pl.col("n_params_lang").max().alias("max_params_lang"),
                pl.col("model").alias("models")))
    # cutoffs on the axis the bins are defined on (language-only N)
    upper = (out["max_params_lang"] * out["min_params_lang"].shift(-1)).sqrt()
    return out.with_columns(cutoff_upper=upper)


def bin_summary(frame: pl.DataFrame, cols: list[str], bin_col: str = "tercile",
                alpha: float = 0.05) -> pl.DataFrame:
    """Mean of each per-model quantity within each bin, with a t interval.

    The model is the unit: the interval is `mean +- t_{n-1} * sd / sqrt(n)`
    over the models in the bin, so it describes how well the bin's average
    model is pinned down given the spread between models. It does not use the
    per-model bootstrap intervals, which describe a different uncertainty
    (resampling items for one model) and are much narrower.

    Args:
        frame: One row per model, with `bin_col` and every column in `cols`.
        cols: Quantities to summarise.
        bin_col: Bin index column, e.g. from `size_terciles`.
        alpha: Two-sided level of the interval.

    Returns:
        Long frame: one row per (bin, quantity) with `n`, `mean`, `sd`, `lo`,
        `hi`.
    """
    from scipy.stats import t as t_dist

    rows = []
    for (b,), grp in frame.sort(bin_col).group_by(bin_col, maintain_order=True):
        for col in cols:
            x = grp[col].drop_nulls().to_numpy().astype(float)
            n, mean = x.size, float(x.mean())
            sd = float(x.std(ddof=1)) if n > 1 else float("nan")
            half = float(t_dist.ppf(1 - alpha / 2, n - 1) * sd / np.sqrt(n)) if n > 1 else float("nan")
            rows.append({bin_col: b, "quantity": col, "n": n, "mean": mean, "sd": sd,
                         "lo": mean - half, "hi": mean + half})
    return pl.DataFrame(rows)


def tercile_table_latex(summary: pl.DataFrame, rows: list[tuple], caption: str, label: str,
                        bin_labels: tuple[str, ...] = TERCILE_LABELS,
                        header_extra: list[str] | list[list[str]] | None = None,
                        digits: int = 2) -> tuple[pd.DataFrame, str]:
    r"""Quantities down, size bins across: `mean [lo, hi]` in every cell.

    Args:
        summary: Output of `bin_summary`.
        rows: `(group, column, typeset name)` per row, in order; consecutive
            rows sharing a group sit under one italic header. A `None` group
            means no header.
        caption, label: LaTeX caption and label.
        bin_labels: Column headers, smallest bin first.
        header_extra: Optional extra header row, one entry per bin (e.g. the
            size range), set below the bin labels; a list of such rows sets
            several (e.g. the range in N and in N_lang).
        digits: Decimals in every cell.

    Returns:
        `(display_frame, latex)`. Every cell is in math mode, so negative
        values carry a true minus sign.
    """
    cell = {(r["tercile"], r["quantity"]): r for r in summary.to_dicts()}
    k = len(bin_labels)

    def fmt(r):
        return rf"${r['mean']:.{digits}f}\ [{r['lo']:.{digits}f}, {r['hi']:.{digits}f}]$"

    body = [rf"\begin{{tabular}}{{@{{}}l{'c' * k}@{{}}}}", r"\toprule",
            " & ".join(["Quantity", *bin_labels]) + r" \\"]
    if header_extra:
        extra_rows = header_extra if isinstance(header_extra[0], (list, tuple)) else [header_extra]
        for extra in extra_rows:
            body.append(" & ".join(["", *extra]) + r" \\")
    group, display = object(), []
    for g, col, name in rows:
        if g != group:
            body.append(r"\midrule")
            if g is not None:
                body.append(rf"\multicolumn{{{k + 1}}}{{@{{}}l}}{{\emph{{{g}}}}} \\")
            group = g
        cells = [fmt(cell[(b, col)]) for b in range(k)]
        indent = r"\quad " if g is not None else ""
        body.append(" & ".join([indent + name, *cells]) + r" \\")
        display.append({"Group": g, "Quantity": name, **dict(zip(bin_labels, cells))})
    body += [r"\bottomrule", r"\end{tabular}"]
    latex = "\n".join([r"\begin{table}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                        r"\centering", *body, r"\end{table}", ""])
    return pd.DataFrame(display), latex

# ── labeling ────────────────────────────────────────────────────────────────

def true_vs_false_labels(y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = (y_true == "True") | (y_true == "False")
    return mask, (y_true[mask] == "True").astype(int)


def true_vs_other_labels(y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every non-True row is negative."""
    mask = np.ones(len(y_true), dtype=bool)
    return mask, (y_true == "True").astype(int)


# ── cluster-bootstrap mAP ───────────────────────────────────────────────────

def cluster_bootstrap_ap(y, s, cluster, n_boot: int = N_BOOT, seed: int = SEED, batch: int = 512, alpha: float = 0.05) -> dict:
    """Cluster-bootstrap mAP: resamples whole clusters (e.g. answer-sets),
    not individual rows, so statements sharing an answer/property aren't
    treated as independent draws."""
    y = np.asarray(y, float)
    cl_idx, _ = pd.factorize(np.asarray(cluster))
    C = cl_idx.max() + 1
    rng = np.random.default_rng(seed)

    order = np.argsort(-np.asarray(s, float), kind="stable")
    ys, cl_ord = y[order], cl_idx[order]

    def wap(CW):
        WS = CW[cl_ord, :]
        cumTP = np.cumsum(WS * ys[:, None], axis=0)
        cumAll = np.cumsum(WS, axis=0)
        num = WS * ys[:, None] * cumTP
        term = np.divide(num, cumAll, out=np.zeros_like(num), where=cumAll > 0)
        return term.sum(axis=0) / cumTP[-1, :]

    def base_rate(CW):
        WS = CW[cl_ord, :]
        return (WS * ys[:, None]).sum(axis=0) / WS.sum(axis=0)

    obs = float(wap(np.ones((C, 1)))[0])
    boot = np.empty(n_boot)
    boot_pi = np.empty(n_boot)
    for st in range(0, n_boot, batch):
        b = min(batch, n_boot - st)
        draws = rng.integers(C, size=(b, C))
        flat = (draws + np.arange(b)[:, None] * C).ravel()
        CW = np.bincount(flat, minlength=b * C).reshape(b, C).T.astype(float)
        boot[st:st + b] = wap(CW)
        boot_pi[st:st + b] = base_rate(CW)

    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    # `base_rate` is the positive share in each resample: the AP a random
    # ranking would reach, so callers can measure AP above chance per draw.
    return dict(ap=obs, ci=(lo, hi), boot=boot, base_rate=float(y.mean()), base_rate_boot=boot_pi)


# ── estimation primitives ────────────────────────────────────────────────────


def fit_logistic_irls(X: np.ndarray, y: np.ndarray, max_iter: int = 50, tol: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Logistic regression by Newton-Raphson / iteratively reweighted least squares.

    Fits `y ~ 1 + X` and also returns the coefficients' asymptotic covariance
    (the inverse Fisher information), so per-coefficient SEs are available
    without adding a `statsmodels` dependency.

    Args:
        X: Predictors *without* an intercept column, shape (n, k); the
            intercept is prepended internally.
        y: Binary outcomes coded 0.0/1.0, shape (n,).
        max_iter: Maximum Newton steps.
        tol: Stop once no coefficient moves by more than this.

    Returns:
        Tuple `(beta, cov)`: the MLE coefficients with the intercept first,
        and their (k+1, k+1) covariance matrix.

    Notes:
        There is no separation check. With perfectly separable data the
        coefficients diverge and `cov` becomes numerically unstable.
    """
    n = X.shape[0]
    Xd = np.column_stack([np.ones(n), X])
    beta = np.zeros(Xd.shape[1])
    for _ in range(max_iter):
        mu = 1.0 / (1.0 + np.exp(-(Xd @ beta)))
        w = np.clip(mu * (1.0 - mu), 1e-10, None)
        grad = Xd.T @ (y - mu)
        hess = -(Xd.T * w) @ Xd
        step = np.linalg.solve(-hess, grad)
        beta_new = beta + step
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    mu = 1.0 / (1.0 + np.exp(-(Xd @ beta)))
    w = np.clip(mu * (1.0 - mu), 1e-10, None)
    hess = (Xd.T * w) @ Xd
    cov = np.linalg.inv(hess)
    return beta, cov


def fit_percentile_transform(train_vals: np.ndarray):
    """Freeze a percentile-of-value (ECDF) mapping estimated on training values.

    Held-out values are mapped through the *training* distribution, so their
    own distribution never informs their scores. This is the rank-based analogue of
    fitting a scaler on train and transforming test with it. Applied to the
    training values themselves it reproduces the usual `rank(average) / n`
    convention up to O(1 / 2n).

    Args:
        train_vals: Values defining the reference distribution.

    Returns:
        A function mapping an array of values to percentiles in [0, 1]. Ties
        get the midpoint of their rank range; values outside the training
        range map to 0 or 1.
    """
    sorted_vals = np.sort(train_vals)
    n = len(sorted_vals)

    def transform(new_vals: np.ndarray) -> np.ndarray:
        left = np.searchsorted(sorted_vals, new_vals, side="left")
        right = np.searchsorted(sorted_vals, new_vals, side="right")
        return (left + right) / (2.0 * n)

    return transform
