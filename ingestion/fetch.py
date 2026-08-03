"""Downloads the raw TLC parquet files and the zone lookup.

Idempotent and resumable: a month already on disk at its expected size is
skipped, so re-running after an interruption costs one HEAD request per month
rather than re-downloading ~3GB. Downloads land on a .part file and are renamed
only on success, so an interrupted run can never leave a truncated parquet that
looks complete to the next run.

This is I/O glue and is deliberately not unit-tested -- the month arithmetic it
depends on lives in months.py, which is pure and is tested exhaustively.
"""

import logging
import pathlib

import requests

from ingestion.months import ZONE_LOOKUP_URL, Month, month_range

RAW_DIR = pathlib.Path(__file__).parent.parent / "data" / "raw"
CHUNK_BYTES = 1 << 20
TIMEOUT_SECONDS = 60

log = logging.getLogger(__name__)


def _remote_size(url: str) -> int | None:
    try:
        resp = requests.head(url, timeout=TIMEOUT_SECONDS, allow_redirects=True)
        resp.raise_for_status()
        return int(resp.headers["content-length"])
    except (requests.RequestException, KeyError, ValueError):
        return None


def _download(url: str, dest: pathlib.Path) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=TIMEOUT_SECONDS) as resp:
        resp.raise_for_status()
        with open(part, "wb") as f:
            for chunk in resp.iter_content(CHUNK_BYTES):
                f.write(chunk)
    part.rename(dest)


def fetch_month(month: Month, raw_dir: pathlib.Path = RAW_DIR) -> pathlib.Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / month.filename

    if dest.exists():
        expected = _remote_size(month.url)
        if expected is None or dest.stat().st_size == expected:
            log.info("skip %s (already present)", month.key)
            return dest
        log.warning(
            "re-downloading %s (size %d != remote %d)", month.key, dest.stat().st_size, expected
        )

    log.info("downloading %s", month.key)
    _download(month.url, dest)
    return dest


def fetch_zone_lookup(raw_dir: pathlib.Path = RAW_DIR) -> pathlib.Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / "taxi_zone_lookup.csv"
    if not dest.exists():
        log.info("downloading zone lookup")
        _download(ZONE_LOOKUP_URL, dest)
    return dest


def run(raw_dir: pathlib.Path = RAW_DIR) -> list[pathlib.Path]:
    fetch_zone_lookup(raw_dir)
    return [fetch_month(m, raw_dir) for m in month_range()]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s ingest %(message)s")
    paths = run()
    total = sum(p.stat().st_size for p in paths)
    print(f"{len(paths)} months on disk, {total / 1e9:.2f} GB")
