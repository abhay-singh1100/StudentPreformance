Student Performance Predictor

This repository contains a training and inference example for the UCI Student Performance dataset.

Quickstart (Windows PowerShell):

1. Create a virtual environment and install dependencies

    python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt

2. Train the model (with CLI options)

    python src\train.py --data data\student-mat.csv --out models\student_rf.joblib --metrics-out models\metrics.json --n-estimators 100 --test-size 0.2

   The above writes `models/student_rf.joblib` and `models/metrics.json` with evaluation metrics.

3. Run the inference CLI

  - Predict by CSV row index (default CSV is `data/student-mat.csv`):

      python src\infer_cli.py --index 0

  - Predict using a JSON sample (inline JSON or file path):

      python src\infer_cli.py --json '{"age":18, "sex":"F", ...}'

  - Batch predict from CSV and write output CSV with a `prediction` column:

      python src\infer_cli.py --csv data\student-mat.csv --out predictions.csv

Files added/updated:
- `src/train.py`: training script with CLI options and metrics JSON output.
- `src/infer_cli.py`: inference CLI supports JSON single-sample and batch CSV -> CSV output.
- `tests/test_train_infer.py`: pytest smoke test.
- `.github/workflows/ci.yml`: GitHub Actions workflow that runs pytest on push/PR.

Notes:
- The dataset `data/student-mat.csv` must be the UCI Student Performance dataset (semicolon-separated).
- The training pipeline now includes SimpleImputer for numeric and categorical features.
- CI expects repository root layout unchanged; workflow installs dependencies from `Student Performance Predictor/requirements.txt` when running from the checked-out repo.
