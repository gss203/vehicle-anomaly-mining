import pytest

import rules


@pytest.mark.parametrize(
    "speed, lat, expected",
    [
        ([0.0, 0.0, 0.0], [23.0, 23.0001, 23.0001], [False, True, False]),
        ([50.0, 50.0, 50.0], [23.0, 23.0001, 23.0001], [False, False, False]),
        ([0.0, 0.0, 0.0], [23.0, 23.00001, 23.00001], [False, False, False]),
    ],
    ids=["positive-drift-stopped", "negative-moving", "negative-small-drift"],
)
def test_rule1_gps_drift(make_df, speed, lat, expected):
    df = make_df(speed=speed, lat=lat)
    assert rules.rule1_gps_drift(df).tolist() == expected

@pytest.mark.parametrize(
    "aeb, fr, expected",
    [
        ([1, 0, 0], [10.0, 50.0, 50.0], [True, False, False]),
        ([1, 0, 0], [20.0, 50.0, 50.0], [False, False, False]),
        ([0, 0, 0], [10.0, 10.0, 10.0], [False, False, False]),
    ],
    ids=["positive-false-aeb", "negative-high-rel-speed", "negative-no-aeb"],
)
def test_rule2_aeb_false(make_df, aeb, fr, expected):
    df = make_df(aeb=aeb, front_rel_speed=fr)
    assert rules.rule2_aeb_false(df).tolist() == expected


@pytest.mark.parametrize(
    "timestamp, speed, expected",
    [
        ([0.0, 0.1, 0.2], [50.0, 80.0, 50.0], [False, True, True]),
        ([0.0, 0.1, 0.2], [50.0, 50.0, 50.0], [False, False, False]),
        ([0.0, 0.5, 1.0], [50.0, 80.0, 50.0], [False, False, False]),
    ],
    ids=["positive-speed-jump", "negative-consistent", "negative-dt-not-0.1"],
)
def test_rule3_speed_accel_conflict(make_df, timestamp, speed, expected):
    df = make_df(timestamp=timestamp, speed=speed)
    assert rules.rule3_speed_accel_conflict(df).tolist() == expected


@pytest.mark.parametrize(
    "timestamp, expected",
    [
        ([0.0, 0.6, 0.7], [False, True, False]),
        ([0.0, 0.1, 0.2], [False, False, False]),
        ([0.0, 0.5, 0.6], [False, False, False]),
    ],
    ids=["positive-dropped-frame", "negative-normal", "negative-boundary-0.5"],
)
def test_rule4_dropped_frames(make_df, timestamp, expected):
    df = make_df(timestamp=timestamp)
    assert rules.rule4_dropped_frames(df).tolist() == expected


@pytest.mark.parametrize(
    "timestamp, expected",
    [
        ([0.0, 0.1, 0.0], [False, False, True]),
        ([0.0, 0.1, 0.2], [False, False, False]),
        ([0.0, 0.1, 0.1], [False, False, False]),
    ],
    ids=["positive-time-backwards", "negative-normal", "negative-boundary-zero"],
)
def test_rule5_timestamp_disorder(make_df, timestamp, expected):
    df = make_df(timestamp=timestamp)
    assert rules.rule5_timestamp_disorder(df).tolist() == expected