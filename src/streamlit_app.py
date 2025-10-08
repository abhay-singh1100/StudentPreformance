"""Simple Streamlit app for making predictions with the trained model."""
import json
import pathlib
import joblib
import pandas as pd
import streamlit as st


ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / 'models' / 'student_rf.joblib'
DEFAULT_CSV = ROOT / 'data' / 'student-mat.csv'


@st.cache_resource
def load_model(path: str = None):
    path = path or DEFAULT_MODEL
    return joblib.load(path)


def load_data(path: str = None):
    path = path or DEFAULT_CSV
    return pd.read_csv(path, sep=';')


def main():
    st.title('Student Performance Predictor')

    st.sidebar.header('Model & Data')
    model_path = st.sidebar.text_input('Model path', str(DEFAULT_MODEL))
    csv_path = st.sidebar.text_input('Default CSV path', str(DEFAULT_CSV))

    model = None
    try:
        model = load_model(model_path)
    except Exception as e:
        st.sidebar.error(f'Failed to load model: {e}')

    st.header('Single sample prediction')
    st.write('Fill in values for a single sample and press Predict')

    # load columns from CSV to build inputs and compute defaults
    df = load_data(csv_path)
    all_features = [c for c in df.columns if c != 'G3']
    # compute defaults: median for numeric, mode for categorical
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    defaults = {}
    for c in all_features:
        if c in numeric_cols:
            try:
                defaults[c] = int(df[c].median())
            except Exception:
                defaults[c] = 0
        else:
            try:
                defaults[c] = df[c].mode().iloc[0]
            except Exception:
                defaults[c] = ''

    feature_cols = [c for c in all_features if c not in ('G3',)]
    sample = {}
    with st.form('single-form'):
        cols = st.columns(3)
        for i, col in enumerate(feature_cols):
            widget_col = cols[i % 3]
            # Use the computed defaults when populating widgets
            if col in numeric_cols:
                sample[col] = widget_col.number_input(col, value=int(defaults.get(col, 0)))
            else:
                opts = sorted(df[col].dropna().unique().tolist())
                if len(opts) > 0 and len(opts) <= 10:
                    # if default not in opts, set index 0
                    default_val = defaults.get(col, opts[0])
                    try:
                        index = opts.index(default_val)
                    except ValueError:
                        index = 0
                    sample[col] = widget_col.selectbox(col, opts, index=index)
                else:
                    sample[col] = widget_col.text_input(col, value=str(defaults.get(col, '')))

        submitted = st.form_submit_button('Predict')

    if submitted and model is not None:
        # ensure all features expected by the pipeline are present
        row = pd.DataFrame([sample])
        # fill missing columns with defaults from training CSV
        for col, val in defaults.items():
            if col not in row.columns:
                row[col] = val

        missing = set(defaults.keys()) - set(row.columns)
        try:
            pred = model.predict(row)
            st.success(f'Prediction: {pred[0]:.4f}')
        except Exception as e:
            # Give a clearer message when feature mismatch occurs
            st.error(f'Prediction failed: {e}')
            st.info('If columns are missing, ensure your sample includes the same features used during training. The app has auto-filled defaults where possible.')

    st.header('Batch predictions (CSV)')
    uploaded = st.file_uploader('Upload a CSV (semicolon separated) for batch predictions', type=['csv'])
    out_csv = st.text_input('Output CSV path (optional)', value='predictions.csv')

    if uploaded is not None and model is not None:
        try:
            batch = pd.read_csv(uploaded, sep=';')
            if 'G3' in batch.columns:
                X = batch.drop(columns=['G3'])
            else:
                X = batch
            preds = model.predict(X)
            batch_out = batch.copy()
            batch_out['prediction'] = preds
            st.write(batch_out.head())
            csv_bytes = batch_out.to_csv(index=False).encode('utf-8')
            st.download_button('Download predictions CSV', csv_bytes, file_name=out_csv)
        except Exception as e:
            st.error(f'Batch prediction failed: {e}')


if __name__ == '__main__':
    main()
