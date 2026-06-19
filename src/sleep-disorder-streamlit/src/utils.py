def load_model(model_path):
    import joblib
    return joblib.load(model_path)

def save_model(model, model_path):
    import joblib
    joblib.dump(model, model_path)

def generate_report(predictions, output_path):
    import pandas as pd
    report = pd.DataFrame(predictions, columns=['Predicted Sleep Disorder'])
    report.to_csv(output_path, index=False)

def display_message(message):
    import streamlit as st
    st.success(message)