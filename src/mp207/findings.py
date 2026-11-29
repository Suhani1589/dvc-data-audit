
import pandas as pd
import numpy as np
import yaml
from pathlib import Path

TRAIN_PATH = Path("data/raw/train.csv")
OUTPUT_PATH = Path("reports/findings.yaml")


def generate_findings():
    df = pd.read_csv(TRAIN_PATH)

    # Basic dataset information
    unique_df = df.drop_duplicates().copy()

    findings = []

    # 1. Exact duplicate rows
    duplicate_rows = df[df.duplicated(keep=False)]
    duplicate_ids = sorted(
        duplicate_rows["record_id"].dropna().unique().tolist()
    )

    findings.append({
        "id": "duplicate_rows",
        "column": "record_id",
        "problem": "Some record IDs appear in identical duplicate rows.",
        "count": len(duplicate_ids),
        "ids": duplicate_ids
    })

    # 2. Screen-hours unit inconsistency
    rural_rows = int((df["circle"] == "Rural").sum())
    other_rows = int((df["circle"] != "Rural").sum())

    findings.append({
        "id": "screen_hours_unit_depends_on_circle",
        "column": "screen_hours",
        "problem": (
            "Rural values are recorded in minutes, while "
            "Urban and Semi-urban values are recorded in hours."
        ),
        "rural_rows": rural_rows,
        "other_rows": other_rows
    })

    # 3. Video duration exceeding screen duration
    screen_minutes = np.where(
        unique_df["circle"] == "Rural",
        unique_df["screen_hours"],
        unique_df["screen_hours"] * 60
    )

    video_exceeds = (
        unique_df["video_minutes"] > screen_minutes
    )

    video_count = int(video_exceeds.sum())

    findings.append({
        "id": "video_longer_than_screen",
        "columns": ["video_minutes", "screen_hours"],
        "problem": (
            "Video duration exceeds screen-on duration after "
            "converting all screen durations to minutes."
        ),
        "count": video_count
    })

    # 4. Target and monthly bill scale inconsistency
    ratio = (
        unique_df["gb_per_day"] /
        unique_df["gb_from_monthly_bill"].replace(0, np.nan)
    )

    matches = (
        (ratio >= 0.95) & (ratio <= 1.05)
    )

    off_by_ten = (
        (ratio >= 9.5) & (ratio <= 10.5)
    )

    findings.append({
        "id": "gb_per_day_scale",
        "columns": ["gb_per_day", "gb_from_monthly_bill"],
        "problem": (
            "The target closely matches monthly bill usage "
            "for many records instead of representing daily usage."
        ),
        "matches_within_5_percent": int(matches.sum()),
        "off_by_about_10x": sorted(
            unique_df.loc[off_by_ten, "record_id"].tolist()
        )
    })

    # 6. Stuck age sensor
    stuck_mask = (
        unique_df["date"].between("2026-02-20", "2026-03-13")
        & (unique_df["age"] == 64)
    )

    stuck_ids = sorted(
        unique_df.loc[stuck_mask, "record_id"].unique().tolist()
    )

    findings.append({
        "id": "stuck_age_sensor",
        "column": "age",
        "problem": "Age sensor remained stuck at 64 during 2026-02-20 to 2026-03-13.",
        "count": len(stuck_ids),
        "ids": stuck_ids
    })

    # 7. Target values above 20
    target_mask = unique_df["gb_per_day"] > 20

    target_ids = sorted(
        unique_df.loc[target_mask, "record_id"].unique().tolist()
    )

    findings.append({
        "id": "target_values_above_20",
        "column": "gb_per_day",
        "problem": "Target values above 20 require 10x scale correction.",
        "count": len(target_ids),
        "ids": target_ids
    })
    # 5. Missing dates
    unique_df["date"] = pd.to_datetime(
        unique_df["date"], errors="coerce"
    )

    expected_dates = pd.date_range(
        "2026-01-01", "2026-06-30", freq="D"
    )

    existing_dates = set(unique_df["date"].dropna().dt.normalize())
    missing_dates = [
        date.strftime("%Y-%m-%d")
        for date in expected_dates
        if date not in existing_dates
    ]

    findings.append({
        "id": "missing_dates",
        "column": "date",
        "problem": (
            "No records exist on some dates between "
            "2026-01-01 and 2026-06-30."
        ),
        "dates": missing_dates
    })

    report = {
        "file": "train.csv",
        "rows_in_file": int(len(df)),
        "unique_records": int(unique_df["record_id"].nunique()),
        "id_range": (
            f"{df['record_id'].min()}-{df['record_id'].max()}"
        ),
        "blank_cells": int(df.isna().sum().sum()),
        "findings": findings
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        yaml.safe_dump(
            report,
            file,
            sort_keys=False,
            allow_unicode=True
        )

    print("Findings report generated:", OUTPUT_PATH)
    print("Rows:", report["rows_in_file"])
    print("Unique records:", report["unique_records"])
    print("Number of findings:", len(findings))


if __name__ == "__main__":
    generate_findings()
