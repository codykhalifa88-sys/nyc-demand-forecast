# Probe R1 — 2GB RAM feasibility

Date: 2026-08-03
Machine: 8 cores, 9.7GB total RAM (~2.6GB available), x86_64, no Docker, no root.

**Verdict: PASS.** Both halves of the pipeline fit in the available memory.

## Curation (DuckDB aggregation)

Two months (2023-01, 2025-01), 6,541,992 raw trips → 165,972 hourly rows.

```
Maximum resident set size:  212,276 KB  =  0.21 GB
Elapsed (wall clock):       0:02.53
Percent of CPU:             230%
```

`memory_limit='1000MB'`, `threads=4`, `preserve_insertion_order=false`.
At 2.3s per 2 months, the full 41-month corpus extrapolates to **under a minute**.
Peak RSS is ~7x under the 1.5GB budget, so curation is comfortably de-risked.

## Training (LightGBM, worst realistic case)

Full-history-scale synthetic matrix: 7,900,000 rows x 30 float32 features (0.95 GB raw),
200 boosting rounds, `objective=quantile alpha=0.74`, `num_leaves=63`, `max_bin=63`.

```
after matrix alloc:  1.05 GB
PEAK RSS:            1.77 GB
trained 200 rounds:  153.9s
Exit status:         0
```

Fits, but this is the **tighter** of the two and the binding constraint on the project.
Consequences carried into the design:

- Keep `max_bin=63` (halves the binned representation vs. the default 255).
- Free the raw `X` matrix after `lgb.Dataset` construction — LightGBM copies into its own
  binned form, so holding both simultaneously is what produces the 1.77GB peak.
- Budget ~2.5 min per training run. A 10-origin backtest x 3 quantiles = 30 runs is
  roughly 77 minutes; acceptable, but it means the backtest is not something to re-run casually.

## Resolved uncertainties

**`union_by_name` handles the schema drift.** Verified directly:

| file | airport fee column | `cbd_congestion_fee` |
|---|---|---|
| 2023-01 | `airport_fee` | absent |
| 2025-01 | `Airport_fee` | present |

`read_parquet([...], union_by_name=true)` yields a single `airport_fee` column (DuckDB
identifiers are case-insensitive) and fills `cbd_congestion_fee` with NULL for 2023.
**No explicit projection layer is needed.**

**Timezone conversion is correct**, verified at the DST boundaries:

| naive local NY | UTC |
|---|---|
| 2025-06-15 12:00 (EDT, UTC-4) | 2025-06-15 16:00 |
| 2025-01-15 12:00 (EST, UTC-5) | 2025-01-15 17:00 |
| 2025-11-02 01:30 (ambiguous, fall-back) | 2025-11-02 06:30 (resolves to EST, the later instant) |
| 2025-03-09 02:30 (nonexistent, spring-forward) | 2025-03-09 07:30 |

## Two findings that change the implementation

**1. The session timezone leaks into results.** Without pinning, DuckDB rendered
`TIMESTAMPTZ` in this machine's local zone (+03:00, Turkey) — so the same query would
produce different-looking output on a CI runner. `SET TimeZone='UTC'` is mandatory in the
connection factory, not optional.

**2. TLC files contain out-of-range timestamps, including trips dated 2008 and 2009.**

| file | rows outside its own month | share |
|---|---|---|
| 2023-01 | 48 (incl. 2 dated 2008-12) | 0.0016% |
| 2025-01 | 22 | 0.0006% |

Negligible by count, severe by consequence: the observed `min(hour_start)` was
**2009-01-01** rather than 2023-01-01. A date spine built naively from `min` to `max`
would generate 265 zones x ~17 years x 8760 hours = **~39M mostly-empty rows** instead of
~7.9M — a 5x blowup that would breach the RAM budget measured above.

Handled by filtering each file to its own expected month during curation, and asserted by
a `dq/` contract so it fails loudly rather than silently inflating the spine.
