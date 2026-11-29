"""Turn the raw training file into the frame the model should see.

The fixes follow the problems found in checks.py. The original CSV is not changed.
"""

import numpy as np
import pandas as pd

from mp207.checks import audit, load_params, read_tables, typo_mask


def clean_frame(train, issues, group_column, target, date_column="date"):
    cleaned = train.copy()

    duplicates = issues["duplicate_rows"]
    if duplicates["present"]:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    mixup = issues["unit_mixup"]
    if mixup["present"]:
        rows = cleaned[group_column] == mixup["group_value"]
        cleaned.loc[rows, mixup["column"]] = (
            cleaned.loc[rows, mixup["column"]] / mixup["factor"]
        )

    typos = issues["target_typos"]
    if typos["present"]:
        rows = typo_mask(cleaned[target])
        cleaned.loc[rows, target] = cleaned.loc[rows, target] / 10

    stuck = issues["stuck_sensor"]
    if stuck["present"]:
        days = pd.to_datetime(cleaned[date_column])
        rows = days.between(stuck["start_date"], stuck["end_date"])
        cleaned.loc[rows, stuck["column"]] = np.nan

    leaking = issues["leaking_column"]
    if leaking["present"] and leaking["column"] in cleaned.columns:
        cleaned = cleaned.drop(columns=[leaking["column"]])

    return cleaned


def clean_train(train, later, holdout, group_column, target):
    issues = audit(train, later, holdout, group_column, target)
    return clean_frame(train, issues, group_column, target)


def main():
    params = load_params()
    columns = params["columns"]
    train, later, holdout = read_tables(params)
    cleaned = clean_train(
        train, later, holdout, columns["group"], columns["target"]
    )
    print(f"raw rows: {len(train)}")
    print(f"cleaned rows: {len(cleaned)}")
    print(f"columns: {list(cleaned.columns)}")
    print(cleaned.describe().to_string())


if __name__ == "__main__":
    main()
