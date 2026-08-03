# Probe R3 — can a GBM actually beat seasonal naive?

Date: 2026-08-03
Scope: 10 busiest zones, 3 months (2024-11 → 2025-01), held-out final week.

**Verdict: PASS.** The GBM beats the best of four baselines at every horizon tested,
by 6–16% MAE. The framing holds and the project proceeds as planned.

## Result (corrected)

| horizon | best baseline | baseline MAE | LightGBM MAE | MASE | improvement |
|---|---|---|---|---|---|
| h=1  | seasonal_naive_168 | 35.860 | 30.083 | 0.8389 | **+16.1%** |
| h=6  | seasonal_naive_168 | 35.860 | 33.678 | 0.9391 | **+6.1%** |
| h=24 | seasonal_naive_168 | 35.860 | 32.278 | 0.9001 | **+10.0%** |

Full baseline family, all horizons: `seasonal_naive_168` 35.860 · `seasonal_naive_24`
47.591 · `blend(naive168, how_mean)` 65.019 · `hour_of_week_mean` 116.013.

This sits squarely in the band the plan predicted for an honest result (5–15%), which is
itself reassuring: a 40% win would have meant the baseline was broken.

## The bug I made, and why it is the headline finding

Two earlier versions of this probe reported **+29.9%** and **+39.3%**. Both were wrong,
in two different ways, and both errors flattered the model. This is exactly how portfolio
ML projects lie, so it is documented rather than quietly fixed.

**Error 1 — comparing against only one baseline.** The first probe scored the GBM against
`seasonal_naive_168` alone. With a single baseline there is no way to know whether it was
a fair opponent.

**Error 2 — shifting the baselines by the horizon.** The second probe applied the
point-in-time shift to the *baselines* as well as the features, computing
`LAG(rides, H+168)`. At h=24 that is `LAG(rides, 192)` — **eight days back, not the same
hour last week**. It destroys the weekly alignment that makes seasonal naive strong, and
handicapped the baseline into an easy win.

The distinction that resolves it:

- **Baselines are target-relative.** "Seasonal naive 168" means predict `y[t]` with
  `y[t-168]`, at every horizon. It is legal whenever `168 >= h`. It does not shift.
- **Features are as_of-relative.** With `as_of = t - h` and `lag_avail = 1`, a feature may
  read `y[t-k]` only for `k >= h + 1`. It does shift.

The tell that the correction worked: `seasonal_naive_168` now scores an identical 35.860 at
h=1, h=6 and h=24 — as it must, since a target-relative baseline cannot depend on the
forecast horizon. In the buggy version it drifted with `h`, which is the symptom to watch for.

This is the strongest argument for the leakage-guard design in the plan. The bug was not
carelessness; it was a plausible-looking line of SQL that produced a *believable* number.
Only the invariant caught it. The three guards exist because code review does not reliably
catch this class of error — I wrote it twice while specifically trying to avoid it.

## Caveats on these numbers

- Toy scale: 10 zones, ~17k train rows, 1,680 test points, a single origin. The full
  10-origin rolling backtest will produce different (and probably more modest) figures.
- Non-monotonic in horizon (h=6 scores worse than h=24), which is almost certainly noise
  at this sample size. If it survives the full backtest it is a real finding worth
  investigating; if it does not, it was noise. Do not report it until the backtest settles it.
- Busiest zones only. The plan predicts the GBM will lose on sparse zones, which is what
  motivates the per-zone model-selection policy — untested here.
- MAE-optimised (`objective=l1`), not the quantile objective the final model uses.

## Reproduce

`/tmp/probe_r3c.py` — the corrected version. The two buggy predecessors (`probe_r3.py`,
`probe_r3b.py`) are retained deliberately as regression material for `tests/test_baselines.py`.
