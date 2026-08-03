"""Calendar features derived from the target timestamp.

THE CORRECTNESS POINT, because it looks like leakage and is not:

Calendar features read `target_hour` directly. Every other feature is forbidden
from doing so. The distinction is between a timestamp and a value:

    the target hour's TIMESTAMP  -- known at prediction time. You always know
                                    which hour you are forecasting for; that is
                                    the question, not the answer.
    the target hour's VALUE      -- unknown. That is what is being predicted.

"It will be 03:00 UTC on a Tuesday" is available at as_of and in production.
"There were 149 rides in that hour" is not. So hour-of-week is legitimate and
`lag_1h` reading forward is not, even though both touch target_hour.

This is why the static leakage guard checks feature expressions against the
demand source rather than banning the identifier outright -- an identifier ban
would be simpler and would also forbid the one legitimate use.

WHY THESE FEATURES MATTER HERE. Without them the model has only lags and
rolling windows, so it infers time-of-day indirectly through lag_24h and
lag_168h. That works on average but fails at steep transitions: forecasting
23:00 EDT from features ending at 21:00 EDT, the recent lags are all evening
peak and nothing says the target is two hours into the quiet period. Observed
directly -- a served prediction of 367 rides against an actual of 149, where
the hour-of-week mean is 167.

Cyclical encoding rather than raw integers: hour 23 and hour 0 are adjacent in
reality but maximally distant as integers. sin/cos on the hour-of-week angle
makes that adjacency representable. A GBM can split its way around raw
integers, but it needs many splits to express "late night" as a contiguous
region, and each split costs depth that could be modelling something else.
"""

import datetime as dt

# Fixed-date US federal holidays plus observed floating ones for the corpus
# window. Hard-coded rather than computed: the floating rules (nth weekday of
# month) are fiddly enough to get subtly wrong, and a wrong holiday flag is
# worse than none. Extending the corpus means extending this list, which is a
# visible act rather than a silent miscalculation.
US_HOLIDAYS: frozenset[dt.date] = frozenset(
    {
        dt.date(2024, 1, 1), dt.date(2024, 1, 15), dt.date(2024, 2, 19),
        dt.date(2024, 5, 27), dt.date(2024, 6, 19), dt.date(2024, 7, 4),
        dt.date(2024, 9, 2), dt.date(2024, 10, 14), dt.date(2024, 11, 11),
        dt.date(2024, 11, 28), dt.date(2024, 12, 25),
        dt.date(2025, 1, 1), dt.date(2025, 1, 20), dt.date(2025, 2, 17),
        dt.date(2025, 5, 26), dt.date(2025, 6, 19), dt.date(2025, 7, 4),
        dt.date(2025, 9, 1), dt.date(2025, 10, 13), dt.date(2025, 11, 11),
        dt.date(2025, 11, 27), dt.date(2025, 12, 25),
        dt.date(2026, 1, 1), dt.date(2026, 1, 19), dt.date(2026, 2, 16),
        dt.date(2026, 5, 25), dt.date(2026, 6, 19), dt.date(2026, 7, 3),
    }
)

CALENDAR_FEATURES = (
    "cal_hour_of_day",
    "cal_day_of_week",
    "cal_hour_of_week",
    "cal_is_weekend",
    "cal_is_holiday",
    "cal_how_sin",
    "cal_how_cos",
    "cal_hod_sin",
    "cal_hod_cos",
)


def sql_expressions(target_col: str = "target_hour", tz: str = "America/New_York") -> list[str]:
    """SQL for each calendar feature, evaluated in LOCAL New York time.

    Local rather than UTC because the behaviour being captured is human: rush
    hour, nightlife, weekends. Those follow the clock on the wall, not UTC. The
    pipeline stores UTC for correctness (see curation/dst.py) and converts back
    here for interpretation, which is the right direction -- the reverse loses
    information at DST boundaries.
    """
    local = f"({target_col} AT TIME ZONE '{tz}')"
    holidays = ", ".join(f"DATE '{d.isoformat()}'" for d in sorted(US_HOLIDAYS))
    how = f"(hour({local}) + 24 * dayofweek({local}))"
    return [
        f"hour({local})::SMALLINT AS cal_hour_of_day",
        f"dayofweek({local})::SMALLINT AS cal_day_of_week",
        f"{how}::SMALLINT AS cal_hour_of_week",
        f"(dayofweek({local}) IN (0, 6))::TINYINT AS cal_is_weekend",
        f"(CAST({local} AS DATE) IN ({holidays}))::TINYINT AS cal_is_holiday",
        f"sin(2 * pi() * {how} / 168.0)::FLOAT AS cal_how_sin",
        f"cos(2 * pi() * {how} / 168.0)::FLOAT AS cal_how_cos",
        f"sin(2 * pi() * hour({local}) / 24.0)::FLOAT AS cal_hod_sin",
        f"cos(2 * pi() * hour({local}) / 24.0)::FLOAT AS cal_hod_cos",
    ]


def is_holiday(d: dt.date) -> bool:
    return d in US_HOLIDAYS


def hour_of_week(when: dt.datetime) -> int:
    """0-167, Sunday 00:00 = 0. Matches DuckDB's dayofweek (Sunday = 0)."""
    return (when.weekday() + 1) % 7 * 24 + when.hour
