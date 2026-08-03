# Backtest results -- horizon 1h, 5 rolling origins

Date: 2026-08-03. Corpus: NYC TLC 2024-06 to 2025-06, 1,317,701 curated hourly rows,
2,385,540 point-in-time feature rows. Origins spaced 21 days, 7-day evaluation windows,
339-hour embargo between folds.

## Headline

| model | MASE (mean +/- std) | MAE | business cost |
|---|---|---|---|
| `lgbm_q0.5` | 0.7840 +/- 0.0431 | 5.51 | $1,419,228 |
| `lgbm_q0.44` | 0.7961 +/- 0.0472 | 5.59 | $1,449,942 |
| `lgbm_q0.74` | 0.9151 +/- 0.0342 | 6.44 | $1,606,109 |
| `seasonal_naive_168` | 1.0000 +/- 0.0000 | 7.05 | $1,784,540 |
| `seasonal_naive_24` | 1.2112 +/- 0.0582 | 8.51 | $2,155,338 |
| `blend_168_roll24` | 1.2183 +/- 0.0723 | 8.55 | $2,180,191 |
| `roll_mean_24` | 1.8996 +/- 0.1279 | 13.33 | $3,402,196 |

## Per-origin business cost ($)

| origin | q0.44 | q0.5 | q0.74 | naive_168 |
|---|---|---|---|---|
| origin_0 | 1,515,980 | 1,499,689 | 1,646,885 | 1,726,728 |
| origin_1 | 1,431,128 | 1,392,833 | 1,570,422 | 1,762,597 |
| origin_2 | 1,450,125 | 1,388,227 | 1,460,802 | 1,698,401 |
| origin_3 | 1,374,985 | 1,387,004 | 1,736,210 | 1,958,713 |
| origin_4 | 1,477,491 | 1,428,389 | 1,616,227 | 1,776,261 |

q0.44 minus q0.5: mean +30,713, std 29,164, worse at 4/5 origins, paired t = 2.35 on 4 df

## Calibration

| model | nominal quantile | empirical coverage | mean bias |
|---|---|---|---|
| `lgbm_q0.44` | 0.44 | **0.563** | +1.801 |
| `lgbm_q0.5` | 0.50 | **0.601** | +0.835 |
| `lgbm_q0.74` | 0.74 | **0.775** | -3.582 |

## Addendum: a feature-name collision, and why the numbers barely moved

An earlier version of these results was computed with **15 effective features, not 16**.

`roll_mean_24h` at `offset=1` and at `offset=168` were two different features sharing one
name, because the naming helper ignored the offset. The failure was quiet in an instructive
way: DuckDB does not reject duplicate output columns, it auto-suffixes the second to
`roll_mean_24h_1`. But `feature_names()` still returned `roll_mean_24h` **twice**, so the
matrix builder read that one column twice and never read the suffixed one. The model trained
on a duplicated column, and the same-hour-last-week rolling mean never existed for it.

Nothing upstream complained -- not the SQL, not the feature build, not the backtest, not the
three leakage guards. It surfaced only when the model registry refused a manifest whose
`feature_order` contained duplicates. `validate_feature_names()` now runs at import.

The whole pipeline was rebuilt and rerun. The effect on the results:

| model | MASE before | MASE after | delta |
|---|---|---|---|
| `lgbm_q0.5` | 0.7848 | 0.7840 | -0.0008 |
| `lgbm_q0.44` | 0.7988 | 0.7961 | -0.0027 |
| `lgbm_q0.74` | 0.9174 | 0.9151 | -0.0023 |

**Negligible** -- the headline moves from +21.5% to +21.6%, and every conclusion is
unchanged. That is not a coincidence: the recovered feature is a 24-hour mean ending one
week back, which is strongly correlated with `lag_168h` and `roll_mean_168h`, both already
present. A GBM extracts little additional signal from a near-duplicate of features it
already has.

Reported as a delta rather than quietly replacing the old number, because "I found a bug,
fixed it, and the result did not change" is a different and more useful claim than
"here is the number".
