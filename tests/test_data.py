import numpy as np
import pandas as pd
import pytest

from src.data import TARGET, load_data, make_features, rmse, split_by_date


@pytest.fixture(scope="module")
def daily():
    return load_data("data/bwi_daily_raw.csv")


def test_no_missing_days_or_values(daily):
    assert len(daily) == 3653
    assert not daily.isna().any().any()


def test_target_is_tomorrows_high(daily):
    data = make_features(daily)
    assert data.loc["2020-06-01", TARGET] == daily.loc["2020-06-02", "TMAX"]


def test_features_never_use_the_future(daily):
    """Changing all later weather must not change today's features."""
    day = pd.Timestamp("2020-06-01")
    changed = daily.copy()
    changed.loc[changed.index > day] += 50
    before = make_features(daily).drop(columns=TARGET).loc[:day]
    after = make_features(changed).drop(columns=TARGET).loc[:day]
    pd.testing.assert_frame_equal(before, after)


def test_splits_are_in_order_and_do_not_overlap(daily):
    train, val, test = split_by_date(make_features(daily))
    assert train.index.max() < val.index.min() <= val.index.max() < test.index.min()
    assert len(val) == 365
    assert len(test) == 731


def test_rmse():
    assert rmse([1, 2], [1, 4]) == pytest.approx(np.sqrt(2))
