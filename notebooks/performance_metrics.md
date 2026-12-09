# Performance metrics: AP, Rel-AP and Shapley share

How the performance numbers in `notebooks/M1-performance.ipynb` are computed.
The code lives in `notebooks/clean_lib.py`: `cluster_bootstrap_ap`, `return_map_table`,
`loco_ap_by_model`, `shapley_ap_split`, `rel_ap_by_model`.

## 1. Task and data

- **Task:** rank statements so that true statements come before false ones. Each
  statement pairs a condition X (subject) with an outcome Y (object), built from PopQA.
- **Labels:** only `True` and `False` statements are kept. The positive class is `True`.
  The positive share (base rate, π) on the holdout is 0.499 for every model.
- **Models:** 27 open-weight LLMs, 135M–72B parameters, in families (Gemma-3, Llama-3,
  OLMo-2, Phi, Qwen-2.5, SmolLM2). Every model scores the same statements.
- **Splits:** the dataset's `train` split, and a holdout formed by pooling `test` and
  `validation`. About 1,886 train statements per model.
- **Clusters:** statements sharing a property and an object, the pair `(prop, outcome)`,
  form one cluster (`set_id`). True and false versions of a fact differ only in the
  subject, so statements within a cluster are not independent. All bootstraps resample
  whole clusters.

## 2. The two scores

- **P = P(Y|X)** (`forward_ptp`): the model's per-token probability of the outcome Y given
  the condition X (forward direction).
- **R = relevance** (`bayes_factor_mean`): a normalised contrast in the backward
  direction. Let t = PTP(X | Y), the per-token probability of the condition given the true
  outcome. Let b = the mean of PTP(X | Y′) over sampled null outcomes Y′ ≠ Y. Then

  $$R = \frac{t - b}{t + b} \in [-1, 1]$$

  R is high when the condition is much more probable under this outcome than under other
  outcomes. Despite the column name, R is a normalised difference, not a likelihood ratio.

## 3. Average precision (AP) and its CI

**AP of a score:** sort statements by score, highest first, with ties kept in input order.
With $y_i \in \{0,1\}$ the label at rank $i$ and $\mathrm{Prec}@i$ the precision among the
top $i$:

$$\mathrm{AP} = \frac{1}{\sum_i y_i} \sum_i y_i \cdot \mathrm{Prec}@i$$

A random ranking has expected AP ≈ π ≈ 0.5, the chance line in the figures.

**Cluster bootstrap** (`cluster_bootstrap_ap`):
- Each resample draws C clusters with replacement from the C clusters.
- Each statement is weighted by how many times its cluster was drawn, and AP is
  recomputed with those weights.
- 2,000 resamples. The 95% CI is the 2.5th–97.5th percentile.
- Each resample also records its weighted base rate π, used for the Shapley share below.

**Evaluation set:** every reported number is computed on the holdout split only. Train is
used only to fit the percentile transform and the logistic regressions in section 4.

**Per-score AP figure** (`performance_row`, `return_map_table`): AP of raw P and of raw R,
separately for each model, on the holdout.

## 4. Combining P and R: held-out logistic regression (`loco_ap_by_model`)

Steps, separately for each model:

1. **Percentile transform.** Map P and R to percentiles of their *train* distribution:
   the empirical CDF with tied values given the midpoint rank. Holdout values are mapped
   through the train ECDF, so the holdout never shapes its own scale.
2. **Fit on train.** Fit three unpenalised logistic regressions (sklearn, `C=np.inf`):
   - P only → AP_P (`ap_a`)
   - R only → AP_R (`ap_b`)
   - P + R → AP_PR (`ap_ab`)
3. **Score the holdout once.** Each AP is computed from the predicted probabilities on
   the holdout statements.
4. **Paired bootstrap.** The three APs are bootstrapped with the same seed and the same
   clusters, so resample k contains the same statements for all three.
   - Every derived quantity below is computed *within each resample*, and its CI is taken
     from those per-resample values.
   - The fitted models are held fixed, so the CI covers evaluation noise only.

AP depends only on the ordering, and the sigmoid preserves ordering. The P + R model
therefore ranks statements by $\beta_P \cdot \mathrm{pct}(P) + \beta_R \cdot \mathrm{pct}(R)$:
a weighted combination of the two percentile scores, with weights fitted by likelihood on
train.

## 5. Derived quantities

All three use the APs from section 4.

### 5.1 Incremental AP, d

$$d = \mathrm{AP}_{PR} - \mathrm{AP}_P$$

- **Meaning:** how many AP points R adds on top of P.
- **Columns:** `d`, plus `d_lo`, `d_hi` (95% CI), `d_se`, and `d_p`, a two-sided bootstrap
  p-value floored at 2/2000.
- **Reading it:** `d_lo` above 0 means R carries information that P lacks.

### 5.2 Relative AP, Rel-AP

$$\text{Rel-AP}_R = \frac{\mathrm{AP}_{PR} - \mathrm{AP}_P}{1 - \mathrm{AP}_P} = \frac{d}{1 - \mathrm{AP}_P}$$

- **Meaning:** the share of P's remaining distance to perfect AP that R closes.
- **Columns:** called `headroom` in `clean_lib`, renamed `rel_ap` in the notebook. CI
  columns are `rel_ap_lo`, `rel_ap_hi`, `rel_ap_se`; the ratio is formed per resample.
- **Chance correction:** rescaling AP so that chance is 0, via
  $(\mathrm{AP} - \pi)/(1 - \pi)$, gives the same Rel-AP because the π terms cancel.
- **Width of the CI:** the denominator shrinks as P improves, so Rel-AP has wider CIs
  for large models.

### 5.3 Shapley share of R, `share_b`

The combined model's AP above chance, $\mathrm{AP}_{PR} - \pi$, is split between P and R.
Each score is credited with the average of its gain when it enters first (its own AP
above chance) and when it enters second (what it adds to the other):

$$\phi_P = \tfrac12\big[(\mathrm{AP}_P - \pi) + (\mathrm{AP}_{PR} - \mathrm{AP}_R)\big]$$

$$\phi_R = \tfrac12\big[(\mathrm{AP}_R - \pi) + (\mathrm{AP}_{PR} - \mathrm{AP}_P)\big]$$

$$\phi_P + \phi_R = \mathrm{AP}_{PR} - \pi, \qquad \text{share}_R = \frac{\phi_R}{\mathrm{AP}_{PR} - \pi}$$

- **Columns:** `phi_a`, `phi_b`, `share_b`, with CI columns `share_b_lo`, `share_b_hi`,
  `share_b_se`. π is the resample's own base rate.
- **Reading it:** 0.5 means P and R contribute equally to the combined model; above 0.5,
  R contributes more.
- **Overlap:** information P and R share is split evenly between them, whereas `d` credits
  all of it to P. So "R's share is 0.5" is not the same claim as "half of R is unique";
  the uniqueness claim rests on `d`.

## 6. Caveats

- **CIs cover evaluation noise only.** Model coefficients are fitted once on train.
  Refitting inside each resample would add fitting noise. With three parameters and
  about 1.9k rows it is likely small, but it was not measured.
- **Ties:** AP breaks tied scores by input order (stable sort). sklearn's
  `average_precision_score` instead treats tied scores as one threshold, so the two can
  differ slightly in the third decimal.
- **Comparing models:** every model is evaluated on the same statements with the same
  base rate, so differences between models are not due to class balance.
