"""Find the seven data problems in the raw training file.

Each function looks at the frame it is given. Nothing here is a stored answer.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

EXACT_FACTORS = (10, 12, 60, 100, 1000)
SENTINEL_VALUES = (-9999, -999, -99, -1, 999, 9999)
MIN_STUCK_DAYS = 7
LEAK_AGREEMENT = 0.90
UNIT_TOLERANCE = 0.10

TEXT_COLUMNS = ("phone_tier", "circle")
NUMERIC_COLUMNS = (
    "age",
    "screen_hours",
    "apps_installed",
    "plan_gb_limit",
    "video_minutes",
    "wifi_hours",
)


def load_params(path="params.yaml"):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def read_tables(params):
    paths = params["paths"]
    train = pd.read_csv(paths["train"])
    later = pd.read_csv(paths["later"])
    holdout = pd.read_csv(paths["holdout"])
    return train, later, holdout


def find_leaking_column(train, holdout, target):
    """A column filled in after the day, so it is missing from the holdout."""
    candidates = [
        column
        for column in train.columns
        if column not in holdout.columns and column != target
    ]
    for column in candidates:
        if not pd.api.types.is_numeric_dtype(train[column]):
            continue
        bill = train[column].replace(0, np.nan)
        ratio = (train[target] / bill - 1).abs()
        if float((ratio < 0.05).mean()) >= LEAK_AGREEMENT:
            return {"present": True, "column": column}
    return {"present": False, "column": None}


def find_unit_mixup(train, group_column, columns):
    """One group recorded a column in another unit. Factor is the exact conversion.

    The group mean is compared with the mean of every other group. A shift is
    kept only when that ratio sits within 10 percent of a whole conversion
    such as 60 (minutes written down as hours).
    """
    best = None
    for column in columns:
        for level, part in train.groupby(group_column, sort=False):
            others = train.loc[train[group_column] != level, column]
            if part.empty or others.empty or others.mean() == 0:
                continue
            ratio = float(part[column].mean() / others.mean())
            for factor in EXACT_FACTORS:
                error = abs(ratio - factor) / factor
                if error <= UNIT_TOLERANCE and (best is None or error < best[0]):
                    best = (error, column, str(level), int(factor))
    if best is None:
        return {
            "present": False,
            "column": None,
            "group_value": None,
            "factor": None,
        }
    _, column, level, factor = best
    return {
        "present": True,
        "column": column,
        "group_value": level,
        "factor": factor,
    }


def find_sentinel(train, columns):
    """A special number typed instead of a blank, repeated many times."""
    best = None
    for column in columns:
        for value in SENTINEL_VALUES:
            count = int((train[column] == value).sum())
            if count >= 10 and (best is None or count > best[0]):
                best = (count, column, value)
    if best is None:
        return {"present": False, "column": None, "value": None, "count": None}
    count, column, value = best
    number = int(value) if float(value).is_integer() else float(value)
    return {"present": True, "column": column, "value": number, "count": count}


def find_duplicate_rows(train):
    extra = int(train.duplicated().sum())
    if extra == 0:
        return {"present": False, "count": None}
    return {"present": True, "count": extra}


def find_stuck_sensor(train, columns, date_column="date"):
    """The longest run of days on which one column never changes."""
    dated = train.copy()
    dated["_day"] = pd.to_datetime(dated[date_column])
    best = None
    for column in columns:
        daily = dated.groupby("_day")[column].agg(["min", "max"])
        constant = daily[daily["min"] == daily["max"]].sort_index()
        if constant.empty:
            continue
        run_start = constant.index[0]
        run_value = constant["min"].iloc[0]
        previous = run_start
        for day, row in list(constant.iterrows())[1:] + [(None, None)]:
            continues = (
                day is not None
                and (day - previous).days == 1
                and row["min"] == run_value
            )
            if continues:
                previous = day
                continue
            length = (previous - run_start).days + 1
            if length >= MIN_STUCK_DAYS and (best is None or length > best[0]):
                best = (length, column, run_start, previous)
            if day is not None:
                run_start = day
                previous = day
                run_value = row["min"]
    if best is None:
        return {
            "present": False,
            "column": None,
            "start_date": None,
            "end_date": None,
        }
    _, column, start, end = best
    return {
        "present": True,
        "column": column,
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
    }


def find_target_typos(train, target):
    """A few targets sit far above the rest, about ten times too big."""
    values = np.sort(train[target].to_numpy(dtype=float))
    if len(values) < 3:
        return {"present": False, "count": None}
    gaps = np.diff(values)
    split = int(np.argmax(gaps))
    upper = train[train[target] >= values[split + 1]]
    gap_is_large = values[split + 1] >= values[split] * 2
    small_group = 0 < len(upper) <= max(1, int(0.05 * len(train)))
    if not (gap_is_large and small_group):
        return {"present": False, "count": None}
    return {"present": True, "count": int(len(upper))}


def _normalise(text):
    return "".join(character for character in str(text).lower().strip() if character.isalnum())


def find_spelling_variants(train, later, columns=TEXT_COLUMNS):
    """The same category written in more than one way. later.csv has the clean set."""
    for column in columns:
        if column not in train.columns or column not in later.columns:
            continue
        raw_levels = {str(value) for value in train[column].dropna().unique()}
        clean_levels = {str(value) for value in later[column].dropna().unique()}
        folded = {_normalise(value) for value in raw_levels}
        messy = raw_levels - clean_levels or len(folded) < len(raw_levels)
        if messy:
            return {
                "present": True,
                "column": column,
                "true_levels": len(clean_levels),
            }
    return {"present": False, "column": None, "true_levels": None}


def audit(train, later, holdout, group_column, target):
    return {
        "leaking_column": find_leaking_column(train, holdout, target),
        "unit_mixup": find_unit_mixup(train, group_column, NUMERIC_COLUMNS),
        "sentinel_value": find_sentinel(train, NUMERIC_COLUMNS),
        "duplicate_rows": find_duplicate_rows(train),
        "stuck_sensor": find_stuck_sensor(train, NUMERIC_COLUMNS),
        "target_typos": find_target_typos(train, target),
        "spelling_variants": find_spelling_variants(train, later),
    }


def typo_mask(series):
    """Rows whose target sits above the large gap found by find_target_typos."""
    values = np.sort(series.to_numpy(dtype=float))
    gaps = np.diff(values)
    split = int(np.argmax(gaps))
    return series >= values[split + 1]


def main():
    params = load_params()
    columns = params["columns"]
    train, later, holdout = read_tables(params)
    issues = audit(train, later, holdout, columns["group"], columns["target"])
    print(yaml.safe_dump({"data_issues": issues}, sort_keys=False))


if __name__ == "__main__":
    main()
