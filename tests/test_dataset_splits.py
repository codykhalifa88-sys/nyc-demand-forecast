import numpy as np
import pytest

from features.spec import DEFAULT_FEATURES, max_lookback
from training.dataset import (
    Split,
    apply_split,
    embargo_hours,
    make_split,
    rolling_origins,
)

H = 1


def test_embargo_covers_horizon_lag_and_the_longest_window():
    got = embargo_hours(H)
    assert got >= max_lookback(DEFAULT_FEATURES)
    assert got == H + 1 + max_lookback(DEFAULT_FEATURES)


def test_split_rejects_eval_before_train_end():
    t = np.datetime64("2025-01-01T00")
    with pytest.raises(ValueError):
        Split("bad", train_end=t, eval_start=t - np.timedelta64(1, "h"), eval_end=t)


def test_make_split_inserts_the_full_embargo():
    train_end = np.datetime64("2025-01-01T00")
    s = make_split("s", train_end, eval_days=7, horizon_hours=H)
    gap_hours = (s.eval_start - s.train_end) / np.timedelta64(1, "h")
    assert gap_hours == embargo_hours(H)


def test_no_eval_feature_window_can_touch_a_training_target():
    """The property the embargo exists to guarantee.

    The earliest hour any eval row's features can read is
    eval_start - horizon - lookback. That must be strictly after train_end.
    """
    train_end = np.datetime64("2025-01-01T00")
    s = make_split("s", train_end, eval_days=7, horizon_hours=H)
    earliest_readable = s.eval_start - np.timedelta64(H + max_lookback(DEFAULT_FEATURES), "h")
    assert earliest_readable > s.train_end


def test_apply_split_produces_disjoint_masks():
    hours = np.arange(
        np.datetime64("2025-01-01T00"), np.datetime64("2025-03-01T00"), np.timedelta64(1, "h")
    )
    s = make_split("s", np.datetime64("2025-01-20T00"), eval_days=7, horizon_hours=H)
    train, ev = apply_split(hours, s)
    assert not np.any(train & ev), "a row cannot be in both folds"
    assert train.sum() > 0 and ev.sum() > 0


def test_embargoed_rows_belong_to_neither_fold():
    hours = np.arange(
        np.datetime64("2025-01-01T00"), np.datetime64("2025-03-01T00"), np.timedelta64(1, "h")
    )
    s = make_split("s", np.datetime64("2025-01-20T00"), eval_days=7, horizon_hours=H)
    train, ev = apply_split(hours, s)
    dropped = (~train) & (~ev) & (hours < s.eval_end)
    assert dropped.sum() == embargo_hours(H) - 1


def test_rolling_origins_are_ordered_and_spaced():
    origins = rolling_origins(
        np.datetime64("2025-01-01T00"), n_origins=5, spacing_days=28, eval_days=7, horizon_hours=H
    )
    assert len(origins) == 5
    ends = [o.train_end for o in origins]
    assert ends == sorted(ends)
    gaps = {(ends[i + 1] - ends[i]) / np.timedelta64(1, "D") for i in range(len(ends) - 1)}
    assert gaps == {28.0}


def test_rolling_origins_each_carry_the_embargo():
    for o in rolling_origins(
        np.datetime64("2025-01-01T00"), n_origins=3, spacing_days=28, eval_days=7, horizon_hours=H
    ):
        assert (o.eval_start - o.train_end) / np.timedelta64(1, "h") == embargo_hours(H)
