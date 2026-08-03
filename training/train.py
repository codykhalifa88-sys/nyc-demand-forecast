"""Rolling-origin backtest: baselines vs LightGBM at several quantiles.

Reports mean +/- std across origins, never a single number. One split is one
sample of a random variable; a model that wins at one origin and loses at four
is a different thing from one that wins at all five, and only the spread tells
you which you have.

Memory discipline (the 2GB budget, docs/evidence/01): features are pulled from
DuckDB straight into numpy via fetchnumpy() -- no pandas, ever -- and the raw
float32 matrix is released as soon as LightGBM has binned it, because holding
both simultaneously is what produced the measured 1.77GB peak.
"""

import json
import logging
import pathlib
import time

import duckdb
import lightgbm as lgb
import numpy as np

from features.compile import feature_names
from training import baselines, metrics
from training.cost import CostModel, business_cost
from training.dataset import apply_split, rolling_origins

CURATED_DIR = pathlib.Path(__file__).parent.parent / "data" / "curated"
RUNS_DIR = pathlib.Path(__file__).parent.parent / "runs"

QUANTILES = (0.5, 0.74, 0.44)
LGB_PARAMS = {
    "num_leaves": 63,
    "learning_rate": 0.05,
    "max_bin": 63,  # halves the binned matrix vs the default 255
    "min_data_in_leaf": 40,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
    "num_threads": 4,
    "seed": 0,
    "deterministic": True,
}
NUM_ROUNDS = 300

log = logging.getLogger(__name__)


def _load(path: pathlib.Path) -> dict:
    con = duckdb.connect()
    cols = feature_names()
    arr = con.execute(
        f"SELECT zone_id, target_hour, y, median_fare, {', '.join(cols)} "
        f"FROM read_parquet('{path}') ORDER BY target_hour, zone_id"
    ).fetchnumpy()
    con.close()
    return arr


def _matrix(arr: dict, mask: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [np.nan_to_num(arr[c][mask].astype(np.float32), nan=0.0) for c in feature_names()]
    )


def run_backtest(
    features_path: pathlib.Path,
    n_origins: int = 5,
    spacing_days: int = 21,
    eval_days: int = 7,
    horizon_hours: int = 1,
) -> dict:
    arr = _load(features_path)
    target_hours = arr["target_hour"].astype("datetime64[h]")
    y_all = arr["y"].astype(np.float64)
    fare_all = arr["median_fare"].astype(np.float64)
    log.info("loaded %s rows, %d features", f"{len(y_all):,}", len(feature_names()))

    lo, hi = target_hours.min(), target_hours.max()
    span_days = (hi - lo) / np.timedelta64(24, "h")
    log.info("corpus %s .. %s (%.0f days)", lo, hi, span_days)

    # Place origins so the last evaluation window still fits inside the corpus.
    total_needed = (n_origins - 1) * spacing_days + eval_days + 30
    first_origin = hi - np.timedelta64(int(total_needed * 24), "h")
    splits = rolling_origins(first_origin, n_origins, spacing_days, eval_days, horizon_hours)

    results = []
    for split in splits:
        train_mask, eval_mask = apply_split(target_hours, split)
        if train_mask.sum() < 5000 or eval_mask.sum() < 200:
            log.warning("%s: too few rows (train=%d eval=%d), skipping",
                        split.name, train_mask.sum(), eval_mask.sum())
            continue

        Xtr, ytr = _matrix(arr, train_mask), y_all[train_mask]
        Xev, yev = _matrix(arr, eval_mask), y_all[eval_mask]
        fare_ev = fare_all[eval_mask]

        # Baselines are TARGET-relative: lag_168h is exactly y[t-168] and does
        # not shift with the horizon. Shifting it is the fake-win bug from
        # docs/evidence/03.
        naive_168 = np.nan_to_num(arr["lag_168h"][eval_mask].astype(np.float64))
        naive_24 = np.nan_to_num(arr["lag_24h"][eval_mask].astype(np.float64))
        how_mean = np.nan_to_num(arr["roll_mean_24h"][eval_mask].astype(np.float64))

        row = {"origin": split.name, "train_rows": int(train_mask.sum()),
               "eval_rows": int(eval_mask.sum()),
               "train_end": str(split.train_end), "eval_start": str(split.eval_start)}

        for name, pred in (
            ("seasonal_naive_168", naive_168),
            ("seasonal_naive_24", naive_24),
            ("roll_mean_24", how_mean),
            ("blend_168_roll24", baselines.blend(naive_168, how_mean)),
        ):
            row[name] = {
                "mae": metrics.mae(yev, pred),
                "mase": metrics.mase(yev, pred, naive_168),
                "cost": business_cost(yev, pred, fare_ev, CostModel()),
            }

        for q in QUANTILES:
            t0 = time.time()
            ds = lgb.Dataset(Xtr, label=ytr, params={"max_bin": LGB_PARAMS["max_bin"]})
            booster = lgb.train({**LGB_PARAMS, "objective": "quantile", "alpha": q},
                                ds, num_boost_round=NUM_ROUNDS)
            del ds
            pred = np.maximum(booster.predict(Xev), 0.0)  # demand cannot be negative
            row[f"lgbm_q{q}"] = {
                "mae": metrics.mae(yev, pred),
                "mase": metrics.mase(yev, pred, naive_168),
                "cost": business_cost(yev, pred, fare_ev, CostModel()),
                "pinball": metrics.pinball_loss(yev, pred, q),
                "coverage": metrics.coverage(yev, pred),
                "bias": metrics.bias(yev, pred),
                "train_seconds": round(time.time() - t0, 1),
            }
            log.info("%s lgbm_q%.2f: MASE %.4f  cost $%,.0f",
                     split.name, q, row[f"lgbm_q{q}"]["mase"], row[f"lgbm_q{q}"]["cost"])

        del Xtr, Xev
        results.append(row)

    return {"horizon_hours": horizon_hours, "n_origins": len(results), "origins": results}


def summarise(report: dict) -> dict:
    """Mean +/- std per model across origins."""
    if not report["origins"]:
        return {}
    models = [k for k, v in report["origins"][0].items() if isinstance(v, dict)]
    out = {}
    for m in models:
        for metric in ("mae", "mase", "cost"):
            vals = [o[m][metric] for o in report["origins"] if m in o]
            out.setdefault(m, {})[metric] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "n": len(vals),
            }
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s train %(message)s")
    import sys

    h = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    path = CURATED_DIR / f"features_h{h}.parquet"
    report = run_backtest(path, horizon_hours=h)
    report["summary"] = summarise(report)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out = RUNS_DIR / f"backtest_h{h}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")
