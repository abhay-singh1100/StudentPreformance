"""Inference CLI to load the saved model and predict.

Usages:
  - Single row by CSV index (default):
      python src/infer_cli.py --model models/student_rf.joblib --csv data/student-mat.csv --index 0

  - Single sample via JSON (keys are column names):
      python src/infer_cli.py --model models/student_rf.joblib --json '{"age":18, ...}'

  - Batch CSV in -> CSV out:
      python src/infer_cli.py --model models/student_rf.joblib --csv input.csv --out predictions.csv
"""
import argparse
import json
import joblib
import pandas as pd
import pathlib
import sys


def load_model(path: str):
    return joblib.load(path)


def predict_row(model, row_df: pd.DataFrame):
    # returns numpy array
    return model.predict(row_df)


def main():
    parser = argparse.ArgumentParser(description='Inference CLI for student model')
    parser.add_argument('--model', type=str, default=str(pathlib.Path(__file__).resolve().parents[1] / 'models' / 'student_rf.joblib'))
    parser.add_argument('--csv', type=str, help='Input CSV file to read rows from (semicolon-separated)')
    parser.add_argument('--index', type=int, default=0, help='Row index to predict when using --csv')
    parser.add_argument('--json', type=str, help='Single-sample JSON string or path to JSON file with keys matching feature columns')
    parser.add_argument('--out', type=str, help='Optional output CSV path for batch predictions')
    args = parser.parse_args()

    model = load_model(args.model)

    if args.json:
        # allow passing JSON string or file path
        try:
            if pathlib.Path(args.json).exists():
                with open(args.json, 'r', encoding='utf8') as f:
                    sample = json.load(f)
            else:
                sample = json.loads(args.json)
        except Exception as e:
            print(f"Failed to parse JSON input: {e}", file=sys.stderr)
            sys.exit(2)

        row = pd.DataFrame([sample])
        pred = predict_row(model, row)
        print(f"Prediction: {pred[0]:.4f}")
        return

    # default: CSV mode
    csv_path = args.csv if args.csv else str(pathlib.Path(__file__).resolve().parents[1] / 'data' / 'student-mat.csv')
    df = pd.read_csv(csv_path, sep=';')

    if 'G3' in df.columns:
        X = df.drop(columns=['G3'])
    else:
        X = df

    if args.out:
        # make predictions for all rows and save
        preds = model.predict(X)
        out_df = df.copy()
        out_df['prediction'] = preds
        out_df.to_csv(args.out, index=False)
        print(f"Wrote predictions to: {args.out}")
    else:
        row = X.iloc[[args.index]]
        pred = model.predict(row)
        print(f"Prediction for row {args.index}: {pred[0]:.4f}")


if __name__ == '__main__':
    main()
