import sys
import pathlib
import tempfile

# Ensure project root is on sys.path so `src` can be imported when tests run from pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import train, infer_cli


def test_train_and_infer():
    # Train a very small model for speed and load it
    model_path, metrics = train.train_and_save(n_estimators=10, test_size=0.3)
    assert pathlib.Path(model_path).exists()

    model = train.joblib.load(model_path)
    # load data and predict first row
    df = train.load_data()
    if 'G3' in df.columns:
        X = df.drop(columns=['G3'])
    else:
        X = df
    pred = model.predict(X.iloc[[0]])
    assert len(pred) == 1
