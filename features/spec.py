"""Feature definitions -- the single source of truth for what the model sees.

The important property of FeatureDef is what it *cannot express*. There is no
field that can reference the target hour. Every window is stated as an offset
backwards from `as_of`, and `as_of` is by construction `target_hour - horizon`.
A feature that peeks at or past its own target is therefore not something the
compiler rejects; it is something you cannot write down.

That is a deliberate trade of expressiveness for safety. A general-purpose
feature DSL would let you write `AVG(rides) OVER (... UNBOUNDED FOLLOWING)`,
and then you would need review or tests to catch it. Here the dataclass is the
guard, and the tests in tests/test_leakage.py exist to prove the guard holds
rather than to find leaks by inspection.

AVAILABILITY_LAG_HOURS deserves its own note. At wall-clock time `as_of`, the
hour bucket [as_of-1, as_of) has only just closed; its trips have not been
collected, published, or loaded. Treating it as readable is the single most
common way a demand model looks better offline than it can ever be live. It is
a named, tested constant here rather than an implicit assumption.
"""

from dataclasses import dataclass

# Hours of ingestion delay assumed before a closed hour is queryable.
AVAILABILITY_LAG_HOURS = 1

VALID_AGGS = frozenset({"value", "mean", "sum", "std", "max", "min"})
VALID_SOURCES = frozenset({"demand_hourly"})


@dataclass(frozen=True)
class FeatureDef:
    """One feature, defined entirely relative to as_of.

    offset_hours  How far back the window END sits from as_of. Must be >=
                  AVAILABILITY_LAG_HOURS -- anything smaller is unknowable.
    window_hours  How many hours the window spans, ending at the offset.
                  1 means a point lag.

    The window is the half-open interval
        (as_of - offset_hours - window_hours,  as_of - offset_hours]
    """

    name: str
    source: str
    column: str
    agg: str
    offset_hours: int
    window_hours: int = 1
    by: tuple[str, ...] = ("zone_id",)

    def __post_init__(self) -> None:
        if self.agg not in VALID_AGGS:
            raise ValueError(f"{self.name}: unknown agg {self.agg!r}")
        if self.source not in VALID_SOURCES:
            raise ValueError(f"{self.name}: unknown source {self.source!r}")
        if self.window_hours < 1:
            raise ValueError(f"{self.name}: window_hours must be >= 1")
        if self.offset_hours < AVAILABILITY_LAG_HOURS:
            raise ValueError(
                f"{self.name}: offset_hours={self.offset_hours} reads inside the "
                f"availability lag of {AVAILABILITY_LAG_HOURS}h -- that data is not "
                f"knowable at as_of"
            )
        if self.agg == "value" and self.window_hours != 1:
            raise ValueError(f"{self.name}: agg='value' requires window_hours=1")

    @property
    def window_start_offset(self) -> int:
        """Offset of the window's (exclusive) start, backwards from as_of."""
        return self.offset_hours + self.window_hours

    @property
    def max_lookback_hours(self) -> int:
        return self.window_start_offset


def _lag(hours: int) -> FeatureDef:
    return FeatureDef(
        name=f"lag_{hours}h", source="demand_hourly", column="rides", agg="value",
        offset_hours=hours,
    )


def _roll(agg: str, window: int, offset: int = AVAILABILITY_LAG_HOURS) -> FeatureDef:
    # The offset must appear in the name whenever it is not the default.
    # Omitting it collided roll_mean_24h@offset=1 with roll_mean_24h@offset=168:
    # two genuinely different features sharing one column name.
    #
    # The failure was quiet in an instructive way. DuckDB does not reject
    # duplicate output columns -- it auto-suffixes the second to
    # `roll_mean_24h_1`. But feature_names() still returned `roll_mean_24h`
    # TWICE, so the matrix builder read that one column twice and never read
    # `roll_mean_24h_1` at all. The model trained on a duplicated column and the
    # same-hour-last-week rolling mean simply never existed for it.
    #
    # Nothing upstream complained. It surfaced only when the registry refused a
    # manifest whose feature_order contained duplicates -- hence
    # validate_feature_names() below, which now runs at import.
    suffix = "" if offset == AVAILABILITY_LAG_HOURS else f"_off{offset}h"
    return FeatureDef(
        name=f"roll_{agg}_{window}h{suffix}", source="demand_hourly", column="rides", agg=agg,
        offset_hours=offset, window_hours=window,
    )


# The default feature set. Lags are chosen to span the three cycles taxi demand
# actually has -- immediate momentum, daily shape, weekly shape -- rather than
# a dense sweep, because a GBM extracts little from near-duplicate lags and each
# one costs memory in a 2GB budget.
DEFAULT_FEATURES: tuple[FeatureDef, ...] = (
    _lag(AVAILABILITY_LAG_HOURS),
    _lag(AVAILABILITY_LAG_HOURS + 1),
    _lag(24),
    _lag(25),
    _lag(48),
    _lag(168),
    _lag(169),
    _lag(336),
    _roll("mean", 3),
    _roll("mean", 24),
    _roll("mean", 168),
    _roll("std", 24),
    _roll("std", 168),
    _roll("max", 24),
    _roll("min", 24),
    _roll("mean", 24, offset=168),
)


def max_lookback(features: tuple[FeatureDef, ...] = DEFAULT_FEATURES) -> int:
    return max(f.max_lookback_hours for f in features)


def validate_feature_names(features: tuple[FeatureDef, ...] = DEFAULT_FEATURES) -> None:
    """Fails on duplicate feature names.

    Duplicates are silent everywhere they matter: DuckDB happily emits two
    columns with the same name, and a dict-based fetch keeps only one. The
    feature is then absent from the model with no error anywhere. Called at
    import time below so a bad spec cannot be used at all.
    """
    from collections import Counter

    dupes = [n for n, c in Counter(f.name for f in features).items() if c > 1]
    if dupes:
        raise ValueError(
            f"duplicate feature names: {dupes}. Two FeatureDefs sharing a name "
            f"collide into one column and one of them silently disappears."
        )


validate_feature_names()
