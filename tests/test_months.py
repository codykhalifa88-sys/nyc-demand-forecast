import pytest

from ingestion.months import Month, month_range


def test_key_and_filename_are_zero_padded():
    m = Month(2023, 1)
    assert m.key == "2023-01"
    assert m.filename == "yellow_tripdata_2023-01.parquet"
    assert m.url.endswith("/trip-data/yellow_tripdata_2023-01.parquet")


def test_next_rolls_over_the_year():
    assert Month(2023, 12).next() == Month(2024, 1)
    assert Month(2023, 1).next() == Month(2023, 2)


def test_month_is_ordered_by_year_then_month():
    assert Month(2023, 2) > Month(2023, 1)
    assert Month(2024, 1) > Month(2023, 12)
    assert sorted([Month(2024, 1), Month(2023, 5)])[0] == Month(2023, 5)


@pytest.mark.parametrize("bad", [0, 13, -1])
def test_rejects_impossible_months(bad):
    with pytest.raises(ValueError):
        Month(2023, bad)


def test_end_iso_is_the_start_of_the_following_month():
    # Exclusive upper bound: using "last second of the month" would silently
    # drop trips in the final second.
    assert Month(2023, 1).end_iso() == "2023-02-01 00:00:00"
    assert Month(2023, 12).end_iso() == "2024-01-01 00:00:00"


def test_month_range_is_inclusive_at_both_ends():
    got = month_range((2023, 11), (2024, 2))
    assert [m.key for m in got] == ["2023-11", "2023-12", "2024-01", "2024-02"]


def test_month_range_single_month():
    assert [m.key for m in month_range((2025, 6), (2025, 6))] == ["2025-06"]


def test_month_range_rejects_reversed_bounds():
    with pytest.raises(ValueError):
        month_range((2025, 6), (2024, 1))
