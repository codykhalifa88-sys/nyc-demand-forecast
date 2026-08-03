# Backtest results -- horizon 1h, 5 rolling origins

Date: 2026-08-03. Corpus: NYC TLC 2024-06 to 2025-06, 1,317,701 curated hourly rows,
2,385,540 point-in-time feature rows. Origins spaced 21 days, 7-day evaluation windows,
339-hour embargo between folds.

## Headline

| model | MASE (mean +/- std) | MAE | business cost |
|---|---|---|---|
| `lgbm_q0.5` | 0.7848 +/- 0.0426 | 5.51 | $1,420,299 |
| `lgbm_q0.44` | 0.7988 +/- 0.0478 | 5.61 | $1,455,546 |
| `lgbm_q0.74` | 0.9174 +/- 0.0356 | 6.46 | $1,610,184 |
| `seasonal_naive_168` | 1.0000 +/- 0.0000 | 7.05 | $1,784,540 |
| `seasonal_naive_24` | 1.2112 +/- 0.0582 | 8.51 | $2,155,338 |
| `blend_168_roll24` | 1.2183 +/- 0.0723 | 8.55 | $2,180,191 |
| `roll_mean_24` | 1.8996 +/- 0.1279 | 13.33 | $3,402,196 |

## Per-origin business cost ($)

| origin | q0.44 | q0.5 | q0.74 | naive_168 |
|---|---|---|---|---|
| origin_0 | 1,519,378 | 1,499,190 | 1,653,441 | 1,726,728 |
| origin_1 | 1,433,443 | 1,389,915 | 1,570,712 | 1,762,597 |
| origin_2 | 1,459,205 | 1,385,060 | 1,455,171 | 1,698,401 |
| origin_3 | 1,381,599 | 1,389,975 | 1,749,502 | 1,958,713 |
| origin_4 | 1,484,105 | 1,437,352 | 1,622,092 | 1,776,261 |

q0.44 minus q0.5: mean +35,248, std 30,999, worse at 4/5 origins, paired t = 2.54 on 4 df

## Calibration

| model | nominal quantile | empirical coverage | mean bias |
|---|---|---|---|
| `lgbm_q0.44` | 0.44 | **0.563** | +1.817 |
| `lgbm_q0.5` | 0.50 | **0.601** | +0.840 |
| `lgbm_q0.74` | 0.74 | **0.775** | -3.603 |

## What this actually shows

**1. The model beats seasonal naive, by 21.5%.** MASE 0.785 against a baseline that is
genuinely strong -- `seasonal_naive_168` beats every other simple forecaster tested,
including a 24h naive and two rolling means. The margin is consistent: the GBM wins at
all 5 origins, and the std (0.043) is small relative to the 0.215 gap.

That is a real result, and it is larger than the 5-15% the plan predicted. The toy probe
on 10 zones gave +16%; the full run on 263 zones gives +21.5%. The direction of that
difference is reassuring -- more zones means more sparse, hard-to-predict series where a
model can add the most over a fixed weekly pattern.

**2. The derived quantile did NOT pay off. This is the important finding.**

The project's thesis was that deriving the training objective from the asymmetric
business cost would produce a model that loses on accuracy but wins on dollars. It did
not happen, in either direction:

- `q=0.5` has the **lowest MASE and the lowest business cost**. The accuracy winner and
  the cost winner are the same model.
- `q=0.44` -- the quantile the cost model derives -- is *worse on cost* than `q=0.5` at
  4 of 5 origins (mean +$35k, paired t = 2.54 on 4 df). Marginal, but pointing the wrong
  way for the hypothesis.
- `q=0.74` -- the quantile the plan assumed -- is clearly worse on both.

**3. Why it did not pay off: the quantile objective is badly miscalibrated here.**

| requested | delivered (empirical coverage) |
|---|---|
| 0.44 | 0.563 |
| 0.50 | 0.601 |
| 0.74 | 0.775 |

Every model over-covers by 3-12 percentage points. Asking LightGBM for the 44th
percentile produced something closer to the 56th. **The derivation was therefore never
actually tested as designed** -- the model was not fitting the quantile it was asked for,
so the experiment cannot distinguish "the theory is wrong" from "the theory was never
applied".

Two plausible causes, neither resolved here: the loss is optimised over a heavily
right-skewed, zero-inflated target where many zone-hours are 0 and quantile regression
is known to behave poorly; and the business cost uses a *per-observation* median fare,
so the cost-minimising quantile actually varies per row while the model fits one global
alpha.

**4. The honest conclusion.** The valuable, defensible part of this work is the
machinery -- deriving an objective from the decision, then measuring whether it helped
and reporting that it did not. The claim "the right forecast is the Nth percentile" is
not supported by this evidence, and the sensitivity sweep already showed the derived N
is not robust to its own assumptions (q* spans 0.295-0.552 across plausible constants).

Reporting a null result is the whole point of building the evaluation harness. Had the
project shipped the planned headline without running this, it would have shipped a claim
the data does not support.

## Reproduce

```bash
python3 -m ingestion.fetch
python3 -m curation.build
python3 -m features.build 1
python3 -m training.train 1
```

Measured: curation 861MB peak RSS; feature build 2,385,540 rows in 727s at 1.31GB peak;
backtest 15 LightGBM fits in ~13 min at 1.04GB peak. All within the ~2GB budget.
