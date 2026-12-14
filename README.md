# Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24991229.svg)](https://doi.org/10.5281/zenodo.24991229)
[![arXiv](https://img.shields.io/badge/arXiv-2612.12407-8140DC.svg)](https://doi.org/10.48550/arXiv.2612.12407)
[![Demo](https://img.shields.io/badge/Demo-Interactive_explainer-2ea44f?style=flat&logo=data:image/svg%2bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0id2hpdGUiIGQ9Ik04IDV2MTRsMTEtN3oiLz48L3N2Zz4=)](https://savcisens.com/argstr)

![Abstract Pipeline](./misc/relevance-flow.png)

Code for the [Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models](https://arxiv.org/abs/2612.12407) preprint.


Given an input $X$, a large language model (LLM) outputs the probability $P(Y | X)$ that an output $Y$ will follow.  An LLM uses such probabilities to generate text, and a user may interpret a high probability as confidence that the output is correct. Yet $P(Y \mid X)$ can be high even when  $X$ _is not relevant to_ the truth of $Y$. 

[Confirmation theory](https://fitelson.substack.com/p/episode-2-a-two-dimensional-theory) treats probability and relevance as two dimensions of argument strength. Reading an LLM's score as a conditional probability $P(Y \mid  X)$ captures only the first.
We adapt a relevance measure for LLMs and ask two questions: 
1. Does the relevance score $R(Y,X)$ distinguish **sound** arguments from **unsound** ones better than probability $P(Y \mid X)$? Sound arguments are arguments with true completed sentences (e.g., $X=$_The capital of France is_ and $Y=$ _Paris_). 
2. How much overlap and absorption is there between probability and relevance (with respect to the task of separating sound from unsound arguments)? 

We answer these questions using 27 instruction-tuned LLMs from six families, ranging from $135$ million to $72$ billion parameters, and templated arguments built from [PopQA](https://huggingface.co/datasets/akariasai/PopQA). 

**Findings.** Relevance distinguishes sound from unsound arguments better than probability alone in 26 of 27 LLMs (statistically significant in 22 with a 5\% significance level). The gap is largest among models with fewer than 2 billion total parameters, where average precision is 0.78 for relevance and $0.67$ for probability. Among LLMs with more than 13 billion parameters, the gap averages $0.03$.

Second, in LLMs with fewer than 2 billion total parameters, probability captures about 23\% of what relevance explains about whether an argument is sound. In LLMs with more than 13 billion parameters, that figure rises to 50\%. 

LLMs with more parameters tend to show greater overlap between probability and relevance scores. After accounting for similarities within model families, we find no clear evidence that vocabulary size or the LLMs' width-to-depth ratio explains this additional overlap.


## Repository

```
src/                    scoring pipeline (Hydra configs in src/configs/)
  run.py                entry point: one model x popqa-quad, all splits
  dataloader/           PopQA loader and the popularity-stratified popqa-quad sampler
  configs/model/        the 27 LLMs (one YAML each)
notebooks/              analysis; one notebook per group of paper tables/figures
data/
  outputs/              model scores (see Data)
  model_meta/           per-model architecture, parameter counts and training facts (Tables A3, A4, A14)
  tables/               expected outputs: every paper table as CSV (csv/ = as printed)
  simulation/           the simulated arguments of Section 2, their documentation and converter
tests/                  unit tests for the loader and the scoring run
```

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```sh
uv sync --extra cpu --group analysis      # analysis only (CPU is enough)
uv sync --extra cu126                     # scoring on CUDA 12.6 (or --extra cu130)
```

Some statistics are run in R through `rpy2`. Install R (≥ 4.3) and these packages:

```r
install.packages("metafor")
```

The PopQA dataset (`akariasai/popqa`) downloads from Hugging Face on first use.

## Data

All data needed for the paper is in this repository under `data/outputs/v0.2.0/<model>/hf/jeopardy/popqa-quad/`

Each LLM  and split has one file, `<model>_<split>_hf_<hash>.tsv`, with one row per statement.
The main TSV columns are:
1.  `condition` ($X$), 
2.  `outcome` ($Y$), 
3.  `stmt_id`, 
4.  `label` (True/False aka Sound/Unsound), 
5.  `forward_ptp` is per-token $P(Y \mid X)$, 
6.  `bayes_factor_mean` (the relevance $R$), 
7.  `backward_ptp` is $P(X \mid Y$), and
8.   the 50 sampled alternatives with their scores (`null_*`). 

## Reproducing the tables and figures

Run the notebooks from `notebooks/` with the `uv` environment. 
`M*` notebooks are mostly for the main text; `A*` notebooks are for the appendix.

| Notebook | Paper output |
|---|---|
| `M1-performance.ipynb` | performance figures; Tables A8, A9, A12, A17, A18 |
| `M2-absorption.ipynb` | absorption figure; Tables A10, A11, A13 |
| `M3-size-features.ipynb` | Table A14 |
| `M4-simulation-correlations.ipynb` | Section 2 simulation numbers |
| `A1_popqa-tables.ipynb` | Table A5 (dataset composition) |
| `A2-model-table.ipynb` | Tables A3, A4 |
| `A3-null-samples-sensitivity.ipynb` | Tables A15, A16 |
| `A4-supplementary-tables.ipynb` | Table A6 (templates) |



## Scoring a model (optional)

To collect the outputs, you can run:

```sh
uv run python src/run.py model=_qwen-2.5-7b device=cuda batch_size=25
```

This builds the popqa-quad dataset and scores train, validation and test. The output goes to `data/outputs/v0.2.0/<model>/hf/jeopardy/popqa-quad/`. Gated models need `HF_TOKEN` (you can insert it in the corresponding config (`src/configs/model`), or use a global variable).


## Tests

```sh
uv run pytest
```

## Citation
```bibtex
@misc{savcisens2026argument
      title={Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models}, 
      author={Germans Savcisens and Branden Fitelson and Tina Eliassi-Rad},
      year={2026},
      eprint={2612.12407},
      archivePrefix={arXiv},
      url={https://arxiv.org/abs/2612.12407},
      doi={10.48550/arXiv.2612.12407}
}
```


## License

MIT, see `LICENSE`. Model metadata in `data/model_meta/` is taken from the [Hugging Face](https://huggingface.co/) repositories and stays under each model's license.


>[!Note]
> We used Claude Code to add  annotations and clean the final code.
