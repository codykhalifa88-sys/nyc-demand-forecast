"""Which months exist, and the URL/path conventions for them.

Pure -- no network, no filesystem. Kept separate from trips.py so the month
arithmetic (which is fiddly and worth testing exhaustively) is not entangled
with HTTP retry logic (which is not worth testing at all).

The availability window is hard-coded rather than discovered, because TLC
publishes on a roughly two-month lag and a probe against a not-yet-published
month returns HTTP 403, not 404 -- so "does this URL 404?" is not a usable
availability test. Bumping FIRST/LAST is a deliberate, reviewable act.
"""

from dataclasses import dataclass

BASE_URL = "https://d37ci6vzurychx.cloudfront.net"
TRIP_URL = BASE_URL + "/trip-data/yellow_tripdata_{year:04d}-{month:02d}.parquet"
ZONE_LOOKUP_URL = BASE_URL + "/misc/taxi_zone_lookup.csv"

FIRST_MONTH = (2023, 1)
LAST_MONTH = (2026, 5)


@dataclass(frozen=True, order=True)
class Month:
    year: int
    month: int

    def __post_init__(self) -> None:
        if not 1 <= self.month <= 12:
            raise ValueError(f"month out of range: {self.month}")

    @property
    def key(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    @property
    def url(self) -> str:
        return TRIP_URL.format(year=self.year, month=self.month)

    @property
    def filename(self) -> str:
        return f"yellow_tripdata_{self.key}.parquet"

    def next(self) -> "Month":
        return Month(self.year + 1, 1) if self.month == 12 else Month(self.year, self.month + 1)

    def start_iso(self) -> str:
        """First instant of this month, naive local New York time."""
        return f"{self.year:04d}-{self.month:02d}-01 00:00:00"

    def end_iso(self) -> str:
        """First instant of the FOLLOWING month -- an exclusive upper bound.

        Exclusive rather than "last second of the month" so the filter is a
        half-open interval and cannot drop the final second of a month.
        """
        nxt = self.next()
        return f"{nxt.year:04d}-{nxt.month:02d}-01 00:00:00"


def month_range(
    first: tuple[int, int] = FIRST_MONTH, last: tuple[int, int] = LAST_MONTH
) -> list[Month]:
    start, end = Month(*first), Month(*last)
    if end < start:
        raise ValueError(f"last month {end.key} precedes first month {start.key}")
    out, cur = [], start
    while cur <= end:
        out.append(cur)
        cur = cur.next()
    return out
