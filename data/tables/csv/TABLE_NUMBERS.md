# Paper tables: label → table number → CSV

Each CSV in this folder is one table of the paper **as the notebook prints it**: same rows,
same columns, same rounding (2 decimals for AP, 3 for slopes, `*` = BH q < 0.05, intervals as
`est [lo, hi]`). Use them to check the PDF cell by cell. The notebooks write the full-precision
numbers to `data/tables/popqa_quad/` when they run.

Table numbers follow the include order of `paper/main.tex` as of 2026-12-08
(main text: 1, 2, ...; appendix: A1, A2, ...). They shift if a table is added or removed.

| Table | Label | Title | CSV |
|---|---|---|---|
| Table 1 | `tab:coherent-benchmark` | Background/literature table; hand-written. | — (hand-written, no notebook) |
| Table A1 | `tab:notation` | Notation; hand-written. | — (hand-written, no notebook) |
| Table A2 | `tab:notation-trends` | Notation for the trend fits; hand-written. | — (hand-written, no notebook) |
| Table A3 | `tab:models` | Summary of the 27 LLMs (six families) scored in our experiments | `models.csv` |
| Table A4 | `tab:model-detailed` | Parameter breakdown and architecture of the 27 LLMs | `model-detailed.csv` |
| Table A5 | `tab:data-rel` | Dataset composition by relation | `data-rel.csv` |
| Table A6 | `tab:templates` | Per-relation templates and counts | `templates.csv` |
| Table A7 | `tab:cr2-vs-standard` | Methods comparison (model-based vs CR2 tests); hand-written. Its df ranges come from `notebooks/M3-size-features.ipynb`. | — (hand-written, no notebook) |
| Table A8 | `tab:ap-by-model` | Held-out average precision by LLM | `ap-by-model.csv` |
| Table A9 | `tab:ap-direction-by-model` | Held-out average precision of the default \(\score{\Prob}{Y}{X}\) and the reversed \(\score{\Prob}{X}{Y}\) conditional probabilities | `ap-direction-by-model.csv` |
| Table A10 | `tab:commonality` | Overlap between $\Prob$ and $\Rel$ by LLM | `commonality.csv` |
| Table A11 | `tab:trends` | Size trends of the per-LLM quantities | `trends.csv` |
| Table A12 | `tab:size-bins` | LLM size bins | `size-bins.csv` |
| Table A13 | `tab:overview-by-tercile` | Aggregates of performance and overlap by parameter count bin | `overview-by-tercile.csv` |
| Table A14 | `tab:size-features` | Trend of \(A_R\) with vocabulary or aspect ratio added | `size-features.csv` |
| Table A15 | `tab:ap-r-null-samples` | $\mathrm{AP}_R$ by number of sampled alternatives | `ap-r-null-samples.csv` |
| Table A16 | `tab:rho-r-null-samples` | Rank agreement between $\Rel$ computed from $k$ sampled alternatives | `rho-r-null-samples.csv` |
| Table A17 | `tab:ap-p-by-relation` | $\mathrm{AP}_{P}$ by LLM and relation | `ap-p-by-relation.csv` |
| Table A18 | `tab:ap-r-by-relation` | $\mathrm{AP}_{R}$ by LLM and relation | `ap-r-by-relation.csv` |

## Notes for checking

- Headers come from the notebook's LaTeX. Where the paper's header was edited by hand they differ:
  `tab:size-bins` (notebook `Tercile, N (B), N_lang (B)`; paper `Bin, Total Params (B), N (B)`),
  `tab:data-rel` (notebook `True/False`; paper `Correct (Sound)/Swapped (Unsound)`),
  `tab:model-detailed` (`Language Params` vs `Language-only Params, N`). The numbers are what to compare.
- Stacked headers are joined with ` | ` (e.g. `Distinct | Y`). Group headings such as *Performance*
  become a `Group` column. `\multirow` family names are repeated on every row.
- Scientific notation `1.1 \times 10^{-11}` is written `1.1e-11`; LaTeX subscripts stay as `AP_{R}`.
