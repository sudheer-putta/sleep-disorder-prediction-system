import pandas as pd

def load_data(uploaded_file, fallback_path="Sleep_health_and_lifestyle_dataset.csv"):
    try:
        if uploaded_file is not None:
            return pd.read_csv(uploaded_file)
        return pd.read_csv(fallback_path)
    except Exception:
        return pd.DataFrame()