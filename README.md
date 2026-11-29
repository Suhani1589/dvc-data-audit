# G014 — MP207 Mobile Data Use (Kochi)

SCSE3040 MLOps mini-project for the Kochi Telecom Circle Office. The model predicts `gb_per_day` (GB of mobile data used in a day). This repository holds the data-lead work: DVC pointers for the raw files, the seven data checks, and the cleaning used before training.

Contributors:

- Vijval Kumar (S24CSEU1596) - Service Lead
- S24CSEU1589 SuhaniBhardwaj
- S24CSEU1601 ARPIT.
- S24CSEU1613 AnmolKakkar

## Raw files

Put the three files from the project zip in `data/raw/`:

- `train.csv` — January to June 2026. Tracked with DVC. Do not commit the CSV, and do not open it in Excel.
- `later.csv` — July and August 2026. Tracked with DVC. Not committed.
- `holdout_features.csv` — September 2026. Committed as a normal file.

## Checks and cleaning

    pip install -r requirements.txt
    PYTHONPATH=src python -m mp207.checks
    PYTHONPATH=src python -m mp207.clean
    pytest

`mp207.checks` reads `params.yaml` and prints the data section of `reports/findings.yaml`. Each check looks at the files. `mp207.clean` applies those findings to a copy of `train.csv` (drop the extra copies, convert Rural `screen_hours` from minutes to hours, divide the mistyped targets by 10, blank the stuck `age` dates, drop `gb_from_monthly_bill`). It prints the result and does not write a new CSV.

Training should call `clean_train` from `mp207.clean` instead of fixing rows inside the training script. The holdout and `later.csv` are already in hours, so that conversion is for `train.csv` only.
