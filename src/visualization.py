import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

def show_basic_plots(df):
    st.subheader("Dataset summary")
    st.write("Columns:", df.columns.tolist())
    if "Sleep Disorder" in df.columns:
        fig, ax = plt.subplots()
        sns.countplot(x="Sleep Disorder", data=df, ax=ax)
        ax.set_title("Sleep Disorder distribution")
        st.pyplot(fig)
    num = df.select_dtypes(include="number")
    if not num.empty:
        fig, ax = plt.subplots(figsize=(8,6))
        sns.heatmap(num.corr(), cmap="coolwarm", ax=ax)
        st.pyplot(fig)