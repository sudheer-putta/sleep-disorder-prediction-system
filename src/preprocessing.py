import pandas as pd

def _split_bp_column(df, col="Blood Pressure"):
    if col not in df.columns:
        return df
    try:
        parts = df[col].astype(str).str.split("/", expand=True)
        if parts.shape[1] >= 2:
            df["Systolic_BP"] = pd.to_numeric(parts[0], errors="coerce").fillna(0).astype(int)
            df["Diastolic_BP"] = pd.to_numeric(parts[1], errors="coerce").fillna(0).astype(int)
        df = df.drop(columns=[col])
    except Exception:
        pass
    return df

def preprocess_df(df):
    df = df.copy()
    df = df.dropna(axis=1, how="all")
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna(df[col].mode().iloc[0] if df[col].notna().any() else "")
        else:
            df[col] = df[col].fillna(df[col].median())
    df = _split_bp_column(df)
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for c in cat_cols:
        df[c] = pd.factorize(df[c])[0]
    df = df.fillna(0)
    return df