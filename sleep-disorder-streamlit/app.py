import streamlit as st
import pandas as pd
from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.models import train_models, predict
from src.visualization import plot_distributions, plot_feature_importance

# Set the title of the app
st.title("Predicting Sleep Disorders Using Machine Learning")

# Load the dataset
data = load_data("data/Sleep_health_and_lifestyle_dataset.csv")

# Preprocess the data
processed_data = preprocess_data(data)

# Display the dataset
st.subheader("Dataset Overview")
st.write(processed_data)

# Display visualizations
st.subheader("Exploratory Data Analysis")
plot_distributions(processed_data)
plot_feature_importance(processed_data)

# Train models and make predictions
st.subheader("Model Predictions")
model_results = train_models(processed_data)
st.write(model_results)

# User input for predictions
st.subheader("Make a Prediction")
user_input = st.text_input("Enter your features here (comma-separated):")
if st.button("Predict"):
    features = [float(x) for x in user_input.split(",")]
    prediction = predict(features)
    st.write(f"Predicted Sleep Disorder: {prediction}")