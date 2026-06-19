import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_data
from src.preprocessing import preprocess_df
from src.models import train_and_eval
from src.visualization import show_basic_plots

st.set_page_config(page_title="Sleep Disorder ML App", layout="wide")
st.title("Sleep Disorder Explorer")

st.sidebar.header("Data")
uploaded = st.sidebar.file_uploader("Upload CSV (optional)", type=["csv"])
df = load_data(uploaded, fallback_path="data/Sleep_health_and_lifestyle_dataset.csv")

if df is None or df.empty:
    st.error("No data found. Upload a CSV or place Sleep_health_and_lifestyle_dataset.csv in the folder.")
    st.stop()

if st.sidebar.checkbox("Show raw data"):
    st.dataframe(df.head())

st.sidebar.header("Preprocessing")
if st.sidebar.button("Run preprocessing"):
    df_proc = preprocess_df(df)
    st.write("Shape:", df_proc.shape)
    st.write(df_proc.describe(include="all"))
    show_basic_plots(df_proc)

st.sidebar.header("Modeling")
target_col = st.sidebar.text_input("Target column", value="Sleep Disorder")
do_train = st.sidebar.button("Train models")

if do_train:
    df_proc = preprocess_df(df)
    if target_col not in df_proc.columns:
        st.error(f"Target column '{target_col}' not found after preprocessing.")
        st.stop()

    X = df_proc.drop(columns=[target_col])
    y = df_proc[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    with st.spinner("Training models..."):
        results = train_and_eval(X_train_scaled, X_test_scaled, y_train, y_test, feature_names=X.columns.tolist())

    st.subheader("Model comparison")
    comp = pd.DataFrame([{
        "model": k,
        "accuracy": v["accuracy"],
        "f1": v["f1"]
    } for k, v in results.items()]).set_index("model")
    st.table(comp)

    for name, r in results.items():
        st.write("###", name)
        st.write("Accuracy:", r["accuracy"])
        st.write("F1 (weighted):", r["f1"])
        st.text("Classification report:")
        st.text(r["report_text"])
        st.write("Confusion matrix:")
        st.write(r["confusion"])
        if "feature_importances" in r:
            st.bar_chart(pd.Series(r["feature_importances"], index=X.columns).sort_values(ascending=False))