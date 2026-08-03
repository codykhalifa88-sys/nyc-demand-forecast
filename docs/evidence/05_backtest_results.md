# Backtest results -- horizons 1h and 24h, 5 rolling origins each

Date: 2026-08-04. Corpus: NYC TLC 2024-06 to 2025-06 -- 1,317,701 curated hourly rows,
2,385,540 point-in-time feature rows, 25 features. Origins spaced 21 days, 7-day
evaluation windows, 339-hour embargo between folds. Never a random split.

## h=1

| model | MASE (mean +/- std) | MAE | business cost |
|---|---|---|---|
| `lgbm_q0.5` | 0.7071 +/- 0.0377 | 4.97 | $1,290,412 |
| `lgbm_q0.44` | 0.7256 +/- 0.0442 | 5.09 | $1,332,742 |
| `lgbm_q0.74` | 0.8201 +/- 0.0370 | 5.78 | $1,446,751 |
| `seasonal_naive_168` | 1.0000 +/- 0.0000 | 7.05 | $1,784,540 |
| `seasonal_naive_24` | 1.2112 +/- 0.0582 | 8.51 | $2,155,338 |
| `blend_168_roll24` | 1.2183 +/- 0.0723 | 8.55 | $2,180,191 |
| `roll_mean_24` | 1.8996 +/- 0.1279 | 13.33 | $3,402,196 |

## h=24

| model | MASE (mean +/- std) | MAE | business cost |
|---|---|---|---|
| `lgbm_q0.5` | 0.6706 +/- 0.0138 | 5.25 | $1,364,501 |
| `lgbm_q0.44` | 0.6870 +/- 0.0275 | 5.37 | $1,404,148 |
| `lgbm_q0.74` | 0.7835 +/- 0.0385 | 6.16 | $1,548,759 |
| `seasonal_naive_168` | 1.0000 +/- 0.0000 | 7.84 | $1,946,600 |
| `blend_168_roll24` | 1.2381 +/- 0.0851 | 9.67 | $2,437,023 |
| `seasonal_naive_24` | 1.2772 +/- 0.0915 | 9.97 | $2,467,641 |
| `roll_mean_24` | 1.8013 +/- 0.1460 | 14.05 | $3,576,922 |

## The edge widens with horizon

| horizon | best model | MASE | vs seasonal naive | cost saved |
|---|---|---|---|---|
| h=1 | `lgbm_q0.5` | 0.7071 +/- 0.0377 | **+29.3%** | $494,128 |
| h=24 | `lgbm_q0.5` | 0.6706 +/- 0.0138 | **+32.9%** | $582,099 |

This was a stated prediction before the run, not a post-hoc reading. Seasonal naive is
strongest at short horizons, where the recent past is highly informative. If the model
were mostly exploiting short-run momentum its edge would NARROW as the horizon grew.
It widens by 3.7 points, and h=24 is also markedly more stable across origins
(+/-0.014 vs +/-0.038) -- consistent with the model having learned structure that
outlasts momentum. A single-horizon evaluation would have hidden this entirely.

## Calendar features: the largest single improvement

| model | before (16 feat) | after (25 feat) | delta |
|---|---|---|---|
| `lgbm_q0.5` | 0.7840 | 0.7071 | -0.0769 |
| `lgbm_q0.44` | 0.7961 | 0.7256 | -0.0705 |
| `lgbm_q0.74` | 0.9151 | 0.8201 | -0.0950 |

Roughly a 10% relative MASE improvement. The model previously had no time-of-day or
day-of-week input at all and inferred them indirectly through lag_24h and lag_168h.
That works on average and fails at transitions -- found by sanity-checking one served
prediction against reality (367 predicted, 149 actual, hour-of-week mean 167), which is
a check no passing test suite performs for you. After the fix the same request returns 222.

## Calibration -- the quantile objective is miscalibrated

| requested | delivered (empirical coverage) |
|---|---|
| 0.44 | **0.569** |
| 0.50 | **0.606** |
| 0.74 | **0.779** |

q0.44 minus q0.5 cost: mean +42,330, worse at 5/5 origins.

