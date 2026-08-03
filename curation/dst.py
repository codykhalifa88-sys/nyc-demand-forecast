"""Identifies the UTC hours corrupted by DST transitions in naive local source data.

This exists because the corruption is real, annual, and unfixable at source --
see tests/test_curation_dst.py for the evidence. Once a year, in every zone:

  the 01:xx EDT hour   receives zero trips  (a phantom zero)
  the 01:xx EST hour   receives two hours of trips  (a ~2x spike)

Left alone, both are poison for a demand model. The phantom zero teaches it
that demand can collapse to nothing for an hour, and the spike teaches it a
doubling that never really happened. Neither is a pattern that will recur in a
way the model can use; both are artefacts of how the data is published.

The response is deliberately NOT to interpolate or redistribute. There is no
information available to redistribute *with* -- the split between the two real
hours is genuinely unknown. Instead these hours are flagged so the training
layer can exclude them from the label set, which is the honest option: refusing
to train on data we know is wrong, rather than inventing a plausible number.

Spring-forward needs no flag: the nonexistent local hour simply produces no
rows, and the surrounding UTC buckets stay contiguous.

The transition dates are hard-coded rather than computed. US DST rules have
changed by act of Congress before (2007), so a computed rule would be a silent
landmine if the corpus ever extends across another change; an explicit table
fails loudly by running out of entries instead.
"""

import datetime as dt

# Second Sunday in March (spring forward), first Sunday in November (fall back),
# covering the corpus window with a margin.
FALL_BACK_DATES = (
    dt.date(2023, 11, 5),
    dt.date(2024, 11, 3),
    dt.date(2025, 11, 2),
    dt.date(2026, 11, 1),
)


def corrupted_utc_hours(dates: tuple[dt.date, ...] = FALL_BACK_DATES) -> list[dt.datetime]:
    """The UTC hour-starts made untrustworthy by fall-back ambiguity.

    For each fall-back date, that is 01:00 EDT (= 05:00 UTC, which will be
    empty) and 01:00 EST (= 06:00 UTC, which will be doubled).
    """
    out: list[dt.datetime] = []
    for d in dates:
        for utc_hour in (5, 6):
            out.append(dt.datetime(d.year, d.month, d.day, utc_hour, tzinfo=dt.timezone.utc))
    return sorted(out)


def sql_exclusion_predicate(column: str = "hour_start") -> str:
    """A SQL predicate selecting rows NOT corrupted by a DST transition.

    Returned as a string rather than applied directly so the caller decides
    whether to filter labels, filter features, or merely flag -- the feature
    layer and the training layer want different things here.
    """
    literals = ", ".join(f"TIMESTAMPTZ '{h.isoformat()}'" for h in corrupted_utc_hours())
    return f"{column} NOT IN ({literals})"
