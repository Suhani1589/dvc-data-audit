"""The checks and the cleaning, on small frames built inside the test."""

import pandas as pd

from mp207.checks import (
    find_duplicate_rows,
    find_leaking_column,
    find_sentinel,
    find_spelling_variants,
    find_stuck_sensor,
    find_target_typos,
    find_unit_mixup,
)
from mp207.clean import clean_frame

FEATURES = [
    "age",
    "screen_hours",
    "apps_installed",
    "plan_gb_limit",
    "video_minutes",
    "wifi_hours",
]


def _base(rows):
    frame = pd.DataFrame(rows)
    for column in FEATURES:
        if column not in frame:
            frame[column] = 5
    return frame


def test_leaking_column_is_the_one_missing_from_holdout():
    train = _base(
        {
            "gb_from_monthly_bill": [2.0, 3.0, 4.0, 5.0],
            "gb_per_day": [2.02, 2.97, 4.1, 4.9],
        }
    )
    holdout = train.drop(columns=["gb_from_monthly_bill", "gb_per_day"])

    found = find_leaking_column(train, holdout, "gb_per_day")

    assert found == {"present": True, "column": "gb_from_monthly_bill"}


def test_unit_mixup_uses_the_exact_factor():
    train = _base(
        {
            "circle": ["Rural"] * 4 + ["Urban"] * 4,
            "screen_hours": [300, 360, 420, 480, 5, 6, 7, 8],
        }
    )

    found = find_unit_mixup(train, "circle", FEATURES)

    assert found["present"] is True
    assert found["column"] == "screen_hours"
    assert found["group_value"] == "Rural"
    assert found["factor"] == 60


def test_sentinel_is_a_repeated_impossible_number():
    train = _base({"apps_installed": [999] * 12 + [20, 21, 22]})

    found = find_sentinel(train, FEATURES)

    assert found["present"] is True
    assert found["column"] == "apps_installed"
    assert found["value"] == 999
    assert found["count"] == 12


def test_duplicate_rows_count_extra_copies_only():
    train = _base(
        {
            "record_id": ["A", "A", "B"],
            "age": [30, 30, 31],
        }
    )

    assert find_duplicate_rows(train) == {"present": True, "count": 1}


def test_stuck_sensor_is_the_long_constant_run():
    days = pd.date_range("2026-02-20", periods=8).strftime("%Y-%m-%d").tolist()
    train = _base({"date": days + ["2026-03-01"], "age": [64] * 8 + [30]})

    found = find_stuck_sensor(train, FEATURES)

    assert found == {
        "present": True,
        "column": "age",
        "start_date": "2026-02-20",
        "end_date": "2026-02-27",
    }


def test_target_typos_count_the_group_above_the_gap():
    train = _base({"gb_per_day": [1, 2, 3, 4, 5, 6, 7, 8, 50]})

    assert find_target_typos(train, "gb_per_day") == {"present": True, "count": 1}


def test_spelling_variants_use_the_clean_levels_from_later():
    train = _base({"phone_tier": ["basic", "Basic ", "mid", "FLAGSHIP"]})
    later = _base({"phone_tier": ["basic", "mid", "flagship"]})

    found = find_spelling_variants(train, later, columns=("phone_tier",))

    assert found == {"present": True, "column": "phone_tier", "true_levels": 3}


def test_clean_frame_applies_the_fixes_the_audit_named():
    train = pd.DataFrame(
        {
            "record_id": ["A", "A", "B", "C"],
            "date": ["2026-02-20", "2026-02-20", "2026-02-21", "2026-03-01"],
            "age": [64, 64, 64, 30],
            "screen_hours": [360.0, 360.0, 6.0, 5.0],
            "apps_installed": [20, 20, 20, 20],
            "plan_gb_limit": [2.0, 2.0, 2.0, 2.0],
            "video_minutes": [30, 30, 30, 30],
            "wifi_hours": [4.0, 4.0, 4.0, 4.0],
            "phone_tier": ["basic", "basic", "mid", "basic"],
            "circle": ["Rural", "Rural", "Urban", "Rural"],
            "gb_from_monthly_bill": [2.0, 2.0, 4.0, 2.5],
            "gb_per_day": [2.0, 2.0, 40.0, 2.5],
        }
    )
    issues = {
        "duplicate_rows": {"present": True, "count": 1},
        "unit_mixup": {
            "present": True,
            "column": "screen_hours",
            "group_value": "Rural",
            "factor": 60,
        },
        "sentinel_value": {"present": False, "column": None, "value": None, "count": None},
        "stuck_sensor": {
            "present": True,
            "column": "age",
            "start_date": "2026-02-20",
            "end_date": "2026-02-21",
        },
        "target_typos": {"present": True, "count": 1},
        "leaking_column": {"present": True, "column": "gb_from_monthly_bill"},
        "spelling_variants": {"present": False, "column": None, "true_levels": None},
    }

    cleaned = clean_frame(train, issues, "circle", "gb_per_day")

    assert len(cleaned) == 3
    assert "gb_from_monthly_bill" not in cleaned.columns
    assert cleaned.loc[cleaned["circle"] == "Rural", "screen_hours"].max() == 6
    assert cleaned["gb_per_day"].max() < 10
    assert cleaned.loc[cleaned["date"] == "2026-03-01", "age"].iloc[0] == 30
    assert cleaned.loc[cleaned["date"] != "2026-03-01", "age"].isna().all()
