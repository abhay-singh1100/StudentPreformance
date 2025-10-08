
"""Train a simple model on the student performance dataset and save it to models/ """
import argparse
import json
import pathlib
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DATA_PATH = pathlib.Path(__file__).resolve().parents[1] / "data" / "student-mat.csv"
MODELS_DIR = pathlib.Path(__file__).resolve().parents[1] / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_data(path=DATA_PATH):
    df = pd.read_csv(path, sep=';')
    return df


def build_pipeline(df: pd.DataFrame):
    # simple target: final grade 'G3' (common in this dataset)
    target_col = 'G3'
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # separate numeric and categorical
    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

    # add simple imputers to handle missing values robustly
    numeric_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols),
        ]
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)

    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
    return pipeline, X, y


def train_and_save(path=DATA_PATH, out_path=MODELS_DIR / 'student_rf.joblib', metrics_out=MODELS_DIR / 'metrics.json', n_estimators=100, test_size=0.2, random_state=42):
    df = load_data(path)
    pipeline, X, y = build_pipeline(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    # allow tuning of n_estimators by replacing the last step if needed
    if 'model' in pipeline.named_steps:
        pipeline.named_steps['model'].set_params(n_estimators=n_estimators)

    pipeline.fit(X_train, y_train)

    # eval
    preds = pipeline.predict(X_test)
    metrics = {
        'r2': float(r2_score(y_test, preds)),
        'mae': float(mean_absolute_error(y_test, preds)),
        'mse': float(mean_squared_error(y_test, preds)),
    }
    joblib.dump(pipeline, out_path)
    try:
        with open(metrics_out, 'w', encoding='utf8') as f:
            json.dump(metrics, f, indent=2)
    except Exception:
        pass
    return out_path, metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train student performance model')
    parser.add_argument('--data', type=str, default=str(DATA_PATH))
    parser.add_argument('--out', type=str, default=str(MODELS_DIR / 'student_rf.joblib'))
    parser.add_argument('--metrics-out', type=str, default=str(MODELS_DIR / 'metrics.json'))
    parser.add_argument('--n-estimators', type=int, default=100)
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--random-state', type=int, default=42)
    args = parser.parse_args()

    model_path, metrics = train_and_save(path=args.data, out_path=pathlib.Path(args.out), metrics_out=pathlib.Path(args.metrics_out), n_estimators=args.n_estimators, test_size=args.test_size, random_state=args.random_state)
    print(f"Saved model to: {model_path}")
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
