"""Compares model-vs-baseline across forecast horizons.

Worth its own script because the comparison tests a real hypothesis rather than
just tabulating. Seasonal naive is strongest at short horizons -- at h=1 the
recent past is highly informative and "same hour last week" is hard to beat. As
the horizon lengthens, recent lags decay in usefulness while trend, calendar
structure and weather persist, so a model's edge over naive should *widen*.

If it does not widen, that is a finding: it would suggest the model is mostly
exploiting short-run momentum rather than learning structure, which is exactly
the kind of thing a single-horizon evaluation hides.
"""

import json
import pathlib

RUNS = pathlib.Path(__file__).parent.parent / "runs"
BASELINE = "seasonal_naive_168"


def load(horizon: int) -> dict | None:
    p = RUNS / f"backtest_h{horizon}.json"
    return json.loads(p.read_text())["summary"] if p.exists() else None


def main(horizons: tuple[int, ...] = (1, 24)) -> None:
    rows = []
    for h in horizons:
        s = load(h)
        if not s:
            print(f"(no backtest for h={h})")
            continue
        models = [k for k in s if k.startswith("lgbm")]
        best = min(models, key=lambda k: s[k]["mase"]["mean"])
        rows.append(
            {
                "horizon": h,
                "best_model": best,
                "mase": s[best]["mase"]["mean"],
                "mase_std": s[best]["mase"]["std"],
                "improvement_pct": (1 - s[best]["mase"]["mean"]) * 100,
                "baseline_mae": s[BASELINE]["mae"]["mean"],
                "model_mae": s[best]["mae"]["mean"],
                "cost_saving": s[BASELINE]["cost"]["mean"] - s[best]["cost"]["mean"],
            }
        )

    if not rows:
        return
    print(f"{'horizon':<9}{'best model':<14}{'MASE':>10}{'vs naive':>11}{'cost saved':>14}")
    print("-" * 60)
    for r in rows:
        print(
            f"h={r['horizon']:<7}{r['best_model']:<14}"
            f"{r['mase']:>7.4f}±{r['mase_std']:<4.3f}"
            f"{r['improvement_pct']:>+10.1f}%{r['cost_saving']:>14,.0f}"
        )

    if len(rows) >= 2:
        a, b = rows[0], rows[-1]
        delta = b["improvement_pct"] - a["improvement_pct"]
        print()
        if delta > 1:
            print(
                f"Edge WIDENS with horizon (+{delta:.1f}pt from h={a['horizon']} to "
                f"h={b['horizon']}) -- consistent with the model learning structure "
                f"that outlasts short-run momentum."
            )
        elif delta < -1:
            print(
                f"Edge NARROWS with horizon ({delta:.1f}pt) -- the model's advantage is "
                f"concentrated in short-run momentum, and it approaches the naive "
                f"baseline as that decays."
            )
        else:
            print(f"Edge is flat across horizons ({delta:+.1f}pt).")

    (RUNS / "horizon_comparison.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
