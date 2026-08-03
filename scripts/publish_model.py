"""Trains a final model on all available history and publishes it to the registry.

Separate from training/train.py on purpose. train.py answers "which model should
we use?" via backtest; this answers "build the artifact we will actually serve",
training on everything up to the end of the corpus rather than holding out an
evaluation window. Conflating the two is how a reported score ends up describing
a different model than the one deployed.

The quantile defaults to 0.5 because that is what the backtest actually selected
-- it won on both MASE and business cost. Overriding it to the cost-derived
0.44 is possible but would deploy a model the evidence says is worse.
"""

import json
import logging
import pathlib
import subprocess
from datetime import datetime, timezone

import duckdb
import lightgbm as lgb
import numpy as np

from features.compile import feature_names
from registry.manifest import build_manifest, model_key
from registry.store import promote, publish
from training.train import LGB_PARAMS, NUM_ROUNDS

CURATED_DIR = pathlib.Path(__file__).parent.parent / "data" / "curated"
RUNS_DIR = pathlib.Path(__file__).parent.parent / "runs"
BUCKET = "nyc-demand-artifacts"
NAME = "demand"

log = logging.getLogger(__name__)


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def run(horizon_hours: int = 1, quantile: float = 0.5) -> str:
    path = CURATED_DIR / f"features_h{horizon_hours}.parquet"
    con = duckdb.connect()
    arr = con.execute(
        f"SELECT y, {', '.join(feature_names())} FROM read_parquet('{path}')"
    ).fetchnumpy()
    con.close()

    X = np.column_stack(
        [np.nan_to_num(arr[c].astype(np.float32), nan=0.0) for c in feature_names()]
    )
    y = arr["y"].astype(np.float64)
    log.info("training on %s rows x %d features", f"{len(y):,}", X.shape[1])

    ds = lgb.Dataset(X, label=y, params={"max_bin": LGB_PARAMS["max_bin"]})
    booster = lgb.train(
        {**LGB_PARAMS, "objective": "quantile", "alpha": quantile}, ds, num_boost_round=NUM_ROUNDS
    )
    del ds, X

    model_bytes = booster.model_to_string().encode()
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    metrics = {}
    backtest = RUNS_DIR / f"backtest_h{horizon_hours}.json"
    if backtest.exists():
        summary = json.loads(backtest.read_text()).get("summary", {})
        key = f"lgbm_q{quantile}"
        if key in summary:
            metrics = {
                "backtest_mase_mean": summary[key]["mase"]["mean"],
                "backtest_mase_std": summary[key]["mase"]["std"],
                "backtest_cost_mean": summary[key]["cost"]["mean"],
            }

    manifest = build_manifest(
        version=version,
        created_at=datetime.now(timezone.utc).isoformat(),
        model_key=model_key(NAME, version),
        model_bytes=model_bytes,
        feature_order=feature_names(),
        quantile=quantile,
        horizon_hours=horizon_hours,
        git_sha=_git_sha(),
        seed=LGB_PARAMS["seed"],
        train_rows=int(len(y)),
        metrics=metrics,
    )

    publish(BUCKET, NAME, manifest, model_bytes)
    promote(BUCKET, NAME, version)
    log.info("published and promoted %s (digest %s)", version, manifest["model_digest"][:23])
    return version


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s publish %(message)s")
    h = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    print(run(h))
