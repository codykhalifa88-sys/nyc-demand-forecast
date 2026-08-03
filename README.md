# NYC Taxi Demand Forecasting — Production ML System

Forecasts taxi pickups per zone per hour across New York City, end to end: raw
public data → out-of-core curation → a point-in-time-correct feature layer →
a trained gradient-boosted model → a served inference endpoint on AWS, with
drift monitoring and infrastructure-as-code.

> **The cost of under-forecasting is not the cost of over-forecasting.** A missed
> rider is a lost fare; a mispositioned driver is some deadhead miles. That
> asymmetry — roughly 2.8:1 — means the right forecast is not the mean, it is the
> **74th percentile**. This project derives that number from the business rather
> than choosing it, trains a model to it, and reports the result honestly even
> where it loses.

**Status: week 1 of 6 (ingestion + curation + data quality).** Later sections of
this README describe work not yet built and are marked as such. Every claim about
something that has run links to a log or screenshot in [`docs/evidence/`](docs/evidence/).

## Why this exists

Forecast quality is not the interesting part — `seasonal_naive_168` (demand at the
same hour last week) is a genuinely strong baseline, and a 5–15% improvement on it
is a good result rather than a disappointing one. The interesting parts are the
ones that decide whether a model survives contact with production:

- **Point-in-time correctness.** Features for a target hour must be computable
  using only what was knowable before it. Getting this wrong produces a model that
  looks excellent offline and fails live.
- **Training/serving consistency.** The features the model is trained on must be
  the features it is served.
- **Honest evaluation.** Time-ordered splits, an embargo between folds, a rolling
  backtest reported as mean ± std, and a baseline strong enough that beating it means
  something.

## Architecture

```
TLC parquet (41 months, 2023-01 .. 2026-05)      taxi_zone_lookup.csv
                    │                                     │
                    ▼                                     ▼
        curation/  DuckDB, memory_limit=1200MB, TimeZone=UTC
                   union_by_name · file/month agreement · DST-correct bucketing
                    │
                    ▼
        data/curated/demand_hourly.parquet   ~7.9M rows
                    │
                    ▼            [week 2+, not yet built]
        features/spec.py  ── one definition, one SQL statement, one as-of guard
              ┌─────┴─────┐
        offline (history)   online (latest as_of) → DynamoDB
              ▼                       │
        training/ → LightGBM q=0.74   │
              ▼                       │
        registry/ S3 + manifest ──────┴──▶ serving/handler.py → API Gateway + Lambda
                                                    │
                                            monitoring/ PSI drift + delayed-label MASE
```

## What is built (week 1)

| Component | Purpose |
|---|---|
| `ingestion/months.py` | Month arithmetic and URL conventions. Pure, exhaustively tested. |
| `ingestion/fetch.py` | Idempotent, resumable downloads. `.part` files, so an interrupted run can't leave a truncated parquet that looks complete. |
| `curation/engine.py` | The only DuckDB connection factory. Pins `memory_limit`, `TimeZone='UTC'`, `temp_directory`. |
| `curation/sql/` | The curation statements, parameterised (runnable as-is in a DuckDB shell). |
| `curation/dst.py` | Identifies the UTC hours corrupted by DST transitions. |
| `dq/` | Table-level contracts with a critical/warning split. Reuses the idiom from a sibling project. |

Measured, on 4 months: **350,636 rows, 3.7s, peak RSS 338MB**. Full-corpus
extrapolation is well under a minute — see [`docs/evidence/01`](docs/evidence/01_probe_memory.md).

## Running it

```bash
pip install -r requirements-dev.txt
python3 -m ingestion.fetch      # ~3GB, idempotent, resumable
python3 -m curation.build       # writes data/curated/*.parquet
pytest tests/ -v
```

## Three bugs worth mentioning

These were all found by running the thing, and each one changed the design.

### 1. DST fall-back corrupts one hour a year, and it cannot be fixed

TLC publishes `tpep_pickup_datetime` as **naive local New York time**. On the
November fall-back date the local hour `01:xx` happens twice — once in EDT, once
in EST — and both are written as the same string. They are
**information-theoretically indistinguishable in the source**. No conversion can
separate them.

Verified in real data (`yellow_tripdata_2024-11`, fall-back 2024-11-03):

```
04:00 UTC   7,395 trips
06:00 UTC   9,869 trips   <-- +2h gap; holds two real hours of demand
07:00 UTC   2,733 trips
```

The `05:00` UTC bucket (01:00 EDT) receives **zero** trips; the `06:00` bucket
(01:00 EST) receives **both** hours'.

Converting to UTC does not repair this — nothing can. What it does is make the
damage **localized and visible** (one empty hour, one doubled hour, once a year)
rather than silently smeared. Naive local bucketing produces 24 buckets for a
25-hour day with no signal that anything happened.

The response in `curation/dst.py` is deliberately **not** to interpolate: the split
between the two real hours is genuinely unknown, so inventing a plausible number
would be dishonest. The affected hours are flagged instead, so the training layer
can exclude them — refusing to train on data known to be wrong.

### 2. A 2009 taxi trip would have blown the memory budget

TLC files contain a handful of records whose pickup timestamp falls outside the
file's own month — including trips dated **2008 and 2009**. Only 48 rows in
`2023-01` (0.0016%).

Negligible by count, severe by consequence: they set `min(hour_start)` to
2009-01-01, and a date spine built from `min..max` would generate
265 zones × ~17 years × 8760 hours ≈ **39M mostly-empty rows** instead of ~7.9M —
a 5× blowup breaching the 2GB memory budget the whole design is built around.

Fixed by requiring each row to agree with the month of the file it came from, and
guarded by `dq/` so a regression fails loudly instead of quietly inflating the spine.

### 3. The Lambda package was going to be 273MB, over a 250MB limit

`pip install lightgbm numpy` pulls **scipy and scikit-learn** transitively →
273MB unzipped, which **exceeds** Lambda's 250MB limit. Worse,
`--platform manylinux2014_x86_64` silently resolves to **lightgbm 3.3.5** instead
of 4.7 (4.7 only ships `manylinux_2_28` wheels) while pip reports success — a
train/serve version-skew hazard.

Fixed by naming the closure explicitly with `--no-deps` (scipy and narwhals are
mandatory — `lightgbm/basic.py` imports them unguarded — but sklearn is not, since
the handler uses `Booster` directly). **161MB, passes.** `scripts/package_lambda.sh`
enforces the limit on every CI run.

One trap: stripping all `tests/` directories breaks the package, because
`scipy._lib.array_api_compat` does `from numpy import *`, which reaches
`numpy._core.tests._natype`. Strip scipy's tests, never numpy's.

## Testing

```bash
pytest tests/ -v     # 32 tests, fully offline
```

Pure cores are tested exhaustively; I/O glue (`ingestion/fetch.py`) is deliberately
untested and says so. The DST tests use a real DuckDB connection rather than mocking
timezone maths, because the timezone maths *is* the thing under test.

## What this does not do yet

Weeks 2–6, in order: the point-in-time feature layer and its three leakage guards ·
baselines, model, rolling backtest and the business-cost table · serving and IaC
against a local AWS emulator · monitoring and dashboard · a time-boxed real AWS
deploy with a budget alarm applied first.

## Cost

Everything to date has run locally for **$0**. The real-AWS phase is a single
time-boxed session (deploy → screenshot → verify → destroy) with a $5 budget alarm
and a confirmed SNS subscription applied *before* any other resource, and a teardown
that sweeps by tag independently of Terraform state.

## Data source

[NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page),
public and unauthenticated. This project is not affiliated with or endorsed by the
NYC Taxi & Limousine Commission.
