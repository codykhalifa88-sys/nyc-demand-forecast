# Model Card — NYC Taxi Demand Forecast

## What it does

Predicts the number of yellow-taxi pickups in a given NYC taxi zone during a given
hour, 1 or 24 hours ahead. One model serves all 263 zones; zone identity reaches it
only through the lag features, not as a categorical input.

## Intended use

A portfolio demonstration of a production ML lifecycle. It is **not** fit for
operational dispatch or repositioning decisions, for reasons in Limitations.

## Training data

NYC TLC yellow-taxi trip records, 2024-06 → 2025-06 (13 contiguous months), public and
unauthenticated. Aggregated to one row per (zone, UTC hour): **1,317,701** rows, expanded
to a dense zero-filled spine of 2,474,280 and then to **2,385,540** point-in-time feature
rows after the lookback requirement.

Excluded: zones 264 ("Unknown") and 265 ("Outside of NYC"); records whose timestamp
disagrees with the month of the file containing them (a real defect — some are dated 2008
and 2009); the two UTC hours per year corrupted by DST fall-back ambiguity.

## Features (25)

| family | count | notes |
|---|---|---|
| point lags | 8 | 1h, 2h, 24h, 25h, 48h, 168h, 169h, 336h before `as_of` |
| rolling stats | 8 | mean/std/max/min over 3h–168h windows |
| calendar | 9 | hour-of-day, day-of-week, hour-of-week, weekend, US holiday, and cyclical sin/cos encodings |

All lag and rolling features are defined as offsets backwards from
`as_of = target_hour − horizon`, and none may read newer than `as_of − 1h`, an explicit
`AVAILABILITY_LAG_HOURS` modelling ingestion delay.

Calendar features read the target *timestamp*, which is legitimate — knowing which hour
you are forecasting is the question, not the answer. That distinction is enforced by
separate static checks on each family.

## Objective

LightGBM quantile regression. The deployed model uses **α = 0.5** because that is what
the backtest selected, winning on both accuracy and business cost. Models at α = 0.44
(derived from the cost model) and α = 0.74 (originally assumed) were evaluated and lost.

Fixed hyperparameters, no search: `num_leaves=63`, `learning_rate=0.05`, `max_bin=63`,
`min_data_in_leaf=40`, 300 rounds, `seed=0`, `deterministic=true`.

## Evaluation

Rolling-origin backtest: 5 origins 21 days apart, 7-day evaluation windows, strict time
ordering, and a **339-hour embargo** between train and eval so no evaluation row's feature
window can touch a training row's target. Never a random split.

Primary metric **MASE** against `seasonal_naive_168`, because zone volumes span roughly 5
to 500 rides/hour and a squared-error metric would measure Midtown almost exclusively.
Results are reported as mean ± std across origins.

See [`evidence/05_backtest_results.md`](evidence/05_backtest_results.md) for the numbers.

## Limitations

**Calibration.** The quantile objective is miscalibrated on this data: requesting α = 0.44
delivered empirical coverage near 0.56. Predicted quantiles should not be read as
probability statements.

**Sparse zones.** Performance was not analysed per-zone. The model is expected to do worse
on low-volume zones, where a fixed weekly pattern is hard to beat; a production system
would likely route those to the naive baseline.

**Label latency.** TLC publishes on roughly a two-month lag, so accuracy monitoring runs
two months behind reality. Prediction drift, not accuracy, is the operational signal.

**Business-cost constants are assumptions.** `P_abandon`, idle minutes, and driver
opportunity cost are judgement calls with no citation found. The sensitivity sweep shows
the cost-optimal quantile spans 0.295–0.552 across plausible values — straddling the
median — so the *direction* of the cost asymmetry is not established.

**Static corpus.** Trained and evaluated on a fixed 13-month window. No retraining
schedule, and no evaluation of how quickly performance decays.

**Yellow taxi only.** Excludes for-hire vehicles (Uber/Lyft), which are the larger and
faster-changing share of NYC trips. Conclusions do not transfer to that market.

## Ethical considerations

The data is aggregated to zone-hour counts and contains no rider identifiers. Zone-level
demand forecasting could in principle contribute to differential service availability
across neighbourhoods; nothing here evaluates equity across zones, and it should not be
used to allocate service without that analysis.

## Reproducing

```bash
python3 -m ingestion.fetch && python3 -m curation.build
python3 -m features.build 1 && python3 -m training.train 1
```

Every run records the git SHA, seed, feature order, row count, and a SHA-256 digest of the
model artifact in its registry manifest. Promotion re-verifies the digest before an
artifact can serve traffic.
