"""Writes dashboard/data.json from the backtest report.

A separate step rather than the dashboard reading runs/*.json directly, so the
dashboard has one stable contract and the training output can change shape
without breaking it.
"""

import json
import pathlib

from training.dataset import embargo_hours

RUNS = pathlib.Path(__file__).parent.parent / "runs"
OUT = pathlib.Path(__file__).parent.parent / "dashboard" / "data.json"


def main(horizon: int = 1) -> None:
    report = json.loads((RUNS / f"backtest_h{horizon}.json").read_text())
    payload = {
        "horizon_hours": report["horizon_hours"],
        "n_origins": report["n_origins"],
        "embargo_hours": embargo_hours(report["horizon_hours"]),
        "summary": report["summary"],
        "origins": [
            {
                "origin": o["origin"],
                "train_end": o["train_end"],
                "eval_rows": o["eval_rows"],
                "models": {
                    k: {"mase": v["mase"], "cost": v["cost"]}
                    for k, v in o.items()
                    if isinstance(v, dict)
                },
            }
            for o in report["origins"]
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    import sys

    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
