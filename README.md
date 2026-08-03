# NYC Taxi Demand Forecasting — Production ML System

Forecasts taxi pickups per zone per hour across New York City: raw public data →
out-of-core curation → a point-in-time-correct feature layer → a gradient-boosted
model evaluated by rolling-origin backtest → a Lambda-shaped inference path, with
drift detection and a model registry.

> **Does deriving the training objective from the business cost beat just optimising
> accuracy?** Theory says yes: under an asymmetric loss the cost-minimising forecast is a
> quantile, not the mean. This project derives that quantile from the data, trains to it,
> and measures the result. **It did not pay off** — the plain median model won on both
> accuracy *and* dollars. That null result, and the calibration failure behind it, is the
> finding.

**Every quantitative claim below links to a log, JSON artifact, or screenshot in
[`docs/evidence/`](docs/evidence/).** Nothing is asserted without something you can check.

![Model evaluation dashboard](docs/screenshots/dashboard.png)

## Results

Corpus: **1,317,701** curated hourly rows (NYC TLC, 2024-06 → 2025-06) →
**2,385,540** point-in-time feature rows. Five rolling origins, 21 days apart,
7-day evaluation windows, **339-hour embargo** between folds.

| model | MASE (mean ± std) | MAE | business cost |
|---|---|---|---|
| **`lgbm_q0.5`** | **0.785 ± 0.043** | 5.51 | **$1.42M** |
| `lgbm_q0.44` | 0.799 ± 0.048 | 5.61 | $1.46M |
| `lgbm_q0.74` | 0.917 ± 0.036 | 6.46 | $1.61M |
| `seasonal_naive_168` | 1.000 | 7.05 | $1.78M |
| `seasonal_naive_24` | 1.211 ± 0.058 | 8.51 | $2.16M |
| `roll_mean_24` | 1.900 ± 0.128 | 13.33 | $3.40M |

**The model beats seasonal naive by 21.5%**, consistently — it wins at all five origins,
and the spread (±0.043) is small against the 0.215 gap. `seasonal_naive_168` is not a
strawman: it beats every other simple forecaster tested.

**But the derived quantile lost.** `q=0.44` — the value the cost model derives — is
*worse on cost* than `q=0.5` at 4 of 5 origins (mean +$35k, paired t = 2.54 on 4 df).
The accuracy winner and the cost winner are the same model. Full analysis:
[`docs/evidence/05`](docs/evidence/05_backtest_results.md).

### Why it lost: the quantile objective is miscalibrated

| requested | delivered (empirical coverage) |
|---|---|
| 0.44 | **0.563** |
| 0.50 | **0.601** |
| 0.74 | **0.775** |

Every model over-covers by 3–12 points. Asking LightGBM for the 44th percentile produced
roughly the 56th. **The hypothesis was therefore never actually tested as designed** — the
model was not fitting the quantile it was asked for, so this cannot distinguish "the theory
is wrong" from "the theory was never applied." Likely causes, unresolved: a heavily
right-skewed, zero-inflated target (many zone-hours are 0), and a business cost that uses
*per-observation* fare, so the cost-minimising quantile varies per row while one global
alpha is fitted.

Reporting this is the point of building the harness. Shipping the planned headline without
running it would have shipped a claim the data does not support.

## The hard part: point-in-time correctness

Leakage is what makes a model look excellent offline and fail live, and code review does
not reliably catch it — while writing the probes for this project I produced a leaking
baseline **twice**, while specifically trying not to.

So leakage here is not forbidden by review, it is **structurally unrepresentable**:

```python
@dataclass(frozen=True)
class FeatureDef:
    offset_hours: int    # window END, backwards from as_of
    window_hours: int    # 1 == a point lag
```

There is no field that can reference the target hour. Every window is an offset backwards
from `as_of = target_hour − horizon`, and `offset_hours` below `AVAILABILITY_LAG_HOURS`
raises — because at wall-clock `as_of` the hour that just closed has not been ingested yet.

Three independent guards prove it holds ([`tests/test_leakage.py`](tests/test_leakage.py)):

1. **Static** — parses the *generated* SQL with sqlglot and asserts the source table is read
   exactly once, inside the single CTE carrying the as-of predicate, and that no feature
   expression references `target_hour`. Same AST-walking technique as a sibling project's
   text-to-SQL validator.
2. **Future-poisoning** — sets every future row to 999999999, rebuilds, asserts output is
   bit-identical. A property test, so it catches features nobody thought to test.
3. **History truncation** — rebuilds against history physically cut at `as_of`. Catches
   dependence on future rows *existing* (global means, unbounded windows), which poisoning
   cannot.

Plus a meta-test that **deliberately breaks the query and asserts guard 2 fires**. A guard
never observed failing is indistinguishable from one that does nothing.

That meta-test also surfaced a real property: removing the join's as-of predicate alone
does *not* leak, because each feature's `FILTER` independently bounds its window. Two
layers must fail together — asserted explicitly so a refactor collapsing them is visible.

## Training/serving skew: solved by materialisation

The serving path computes **no features**. `features/materialize.py` runs the *same compiled
SQL* for the latest `as_of` and writes vectors to DynamoDB; the handler does a point read and
`predict()`. The bytes served are the bytes training produced, so skew is impossible by
construction rather than by discipline.

The cost, stated plainly: the endpoint can only answer for materialised `as_of` values, and a
failed materialisation job would otherwise serve stale features silently. Hence
`feature_freshness_seconds` on every response and a **503** past the threshold — a confidently
wrong number is worse than an error.

## Architecture

```
TLC parquet (13 months)                     taxi_zone_lookup.csv
        │                                            │
        ▼                                            ▼
curation/  DuckDB · memory_limit=1200MB · TimeZone=UTC
           union_by_name · file/month agreement · DST-correct UTC bucketing
        │
        ▼
demand_hourly.parquet (1.32M rows) ──▶ dq/ contracts (critical vs warning)
        │
        ▼
features/spec.py ── ONE definition ── ONE SQL statement ── ONE as-of guard
   ┌────┴────┐
offline      online (latest as_of) → DynamoDB
   ▼                    │
training/ backtest      │
   ▼                    │
registry/ S3 + manifest ┴─▶ serving/handler.py ─┬─ local_server.py (uvicorn shim)
                                                 └─ API Gateway v2 → Lambda
                                                          │
                                              monitoring/ PSI drift
```

## Structure

| Module | Purpose |
|---|---|
| `ingestion/` | Idempotent resumable downloads; pure month arithmetic |
| `curation/` | DuckDB engine factory, parameterised SQL, DST-corruption detection |
| `dq/` | Table-level contracts, critical/warning split |
| `features/` | `spec.py` (the source of truth), `compile.py` (pure SQL generation), `build.py`, `materialize.py` |
| `training/` | Baselines, metrics, cost model, splits with embargo, backtest |
| `registry/` | Immutable versions + alias promotion, digest-verified |
| `serving/` | One handler, two transports; pure event parsing |
| `monitoring/` | PSI and KS drift, hand-rolled in numpy |
| `aws/clients.py` | The **only** `boto3.client` call in the repo |

## Running it

```bash
pip install -r requirements-dev.txt
python3 -m ingestion.fetch          # idempotent, resumable
python3 -m curation.build           # 1.32M rows, 861MB peak RSS
python3 -m features.build 1         # 2.39M rows, 727s, 1.31GB peak RSS
python3 -m training.train 1         # 15 LightGBM fits, ~13min, 1.04GB peak
PYTHONPATH=. python3 scripts/export_dashboard.py
cd dashboard && python3 -m http.server 8902
```

All measured within the ~2GB budget this machine has — see
[`docs/evidence/01`](docs/evidence/01_probe_memory.md).

## Testing

```bash
pytest tests/ -v     # 132 tests, fully offline
ruff check .
```

Pure cores are tested exhaustively; I/O glue is deliberately untested and says so. Metrics
are checked against **sklearn as an oracle** (a dev dependency — it must never enter the
serving package). The registry round-trips against a **real moto S3 server**, including
rollback and corruption detection. `tests/test_aws_clients.py` greps the source tree to
enforce the single-boto3-entrypoint rule structurally.

## Five bugs worth mentioning

All found by running the thing. Each changed the design.

**1. I produced a fake +39% ML win, twice.** Early probes reported +29.9% and +39.3% over
baseline. Both were wrong. The worst version shifted the *baselines* by the forecast
horizon, turning "same hour last week" into "eight days ago" and destroying the weekly
alignment that makes seasonal naive strong. Baselines are **target-relative** (`y[t-168]` at
every horizon); only features shift by `horizon + lag`. The tell: a baseline's error moving
when only the horizon changes. Now asserted in `tests/test_metrics.py`.

**2. DST fall-back corrupts one hour a year and cannot be fixed.** TLC publishes naive local
time, so both `01:xx EDT` and `01:xx EST` are written identically — information-theoretically
indistinguishable. Verified in real data (2024-11-03): the `05:00` UTC bucket receives
**zero** trips while `06:00` receives 9,869, roughly double its neighbours. UTC conversion
doesn't repair this; it makes the damage **localized and visible** instead of silently
smeared across a 25-hour day. `curation/dst.py` flags those hours rather than interpolating,
because the split is genuinely unknown and inventing a number would be dishonest.

**3. A 2009 taxi trip would have blown the memory budget.** 48 rows (0.0016%) fall outside
their file's own month. Negligible by count; they set `min(hour_start)` to 2009-01-01, and a
naive date spine would generate ~39M mostly-empty rows instead of 7.9M — a 5× blowup.

**4. The Lambda package was heading for 273MB against a 250MB limit.** `pip install lightgbm`
pulls scipy *and* sklearn transitively. And `--platform manylinux2014_x86_64` silently
installs **lightgbm 3.3.5** instead of 4.7 while reporting success — a train/serve skew
hazard. Fixed with `--no-deps` and `manylinux_2_28`: **161MB**, gated in CI. One trap:
stripping all `tests/` dirs breaks it, because `scipy._lib.array_api_compat` does
`from numpy import *` → `numpy._core.tests._natype`. Strip scipy's, never numpy's.

**5. The cost model's headline number was never computed.** This project was planned around
an assumed 2.8:1 under/over ratio implying a 74th-percentile objective. Doing the arithmetic
gives **0.80:1 and q\* = 0.44** — over-forecasting is the *more* expensive error, and the
optimum sits *below* the median. The 3×3 sensitivity sweep then puts q\* between **0.295 and
0.552**, straddling 0.5: the direction of the asymmetry is not robust to its own assumptions.
Reported rather than tuned away.

## What this deliberately does not do

No Airflow (a sibling project has it), no streaming (two siblings have it), no deep learning
(2GB RAM, and GBMs are competitive on tabular multi-series demand), **no LLM anywhere** — the
whole point is demonstrating non-LLM ML. No Feast: hand-rolled, because hiding the
mechanism defeats the purpose. No hyperparameter search: a fixed configuration, since search
would burn the memory budget for marginal MASE.

**Not yet done:** the real-AWS deploy. Terraform applies **7 of 8 resources against moto**
(S3, DynamoDB, IAM, CloudWatch logs + alarms, SNS, API Gateway v2 — verified independently of
Terraform state, [`docs/evidence/02`](docs/evidence/02_probe_moto_terraform_packaging.md)).
Budgets fails locally because moto cannot resolve an account ID, which is acceptable since
budgets are applied to *real* AWS first as the cost guardrail. Deploying for real requires AWS
credentials and is a deliberate, time-boxed, opt-in step.

## Cost

**Everything to date ran locally for $0.** The real-AWS phase is one time-boxed session
(deploy → screenshot → verify → destroy) with a **$5 budget alarm and a confirmed SNS
subscription applied before any other resource**, and a teardown that sweeps by tag
independently of Terraform state — because Lambda-created CloudWatch log groups are not in
state, survive `destroy`, and accrue charges forever.

## Data source

[NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page),
public and unauthenticated. Not affiliated with or endorsed by the NYC Taxi & Limousine
Commission.
