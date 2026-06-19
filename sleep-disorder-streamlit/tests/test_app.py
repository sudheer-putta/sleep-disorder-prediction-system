import streamlit as st
import pandas as pd
from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.models import predict_sleep_disorder
from src.visualization import plot_sleep_disorder_distribution, plot_feature_importance

def main():
    st.title("Sleep Disorder Prediction App")
    
    # Load and preprocess data
    df = load_data("data/Sleep_health_and_lifestyle_dataset.csv")
    df = preprocess_data(df)
    
    # Display data
    st.subheader("Dataset Overview")
    st.write(df.head())
    
    # Visualizations
    st.subheader("Distribution of Sleep Disorders")
    plot_sleep_disorder_distribution(df)
    
    st.subheader("Feature Importance")
    plot_feature_importance(df)
    
    # User input for prediction
    st.subheader("Predict Sleep Disorder")
    user_input = {}
    user_input['Age'] = st.number_input("Age", min_value=0)
    user_input['Gender'] = st.selectbox("Gender", options=['Male', 'Female'])
    user_input['Occupation'] = st.selectbox("Occupation", options=df['Occupation'].unique())
    user_input['BMI Category'] = st.selectbox("BMI Category", options=df['BMI Category'].unique())
    user_input['Physical Activity Level'] = st.number_input("Physical Activity Level", min_value=0)
    user_input['Stress Level'] = st.number_input("Stress Level", min_value=0)
    user_input['Sleep Duration'] = st.number_input("Sleep Duration (hours)", min_value=0)
    user_input['Quality of Sleep'] = st.number_input("Quality of Sleep (1-10)", min_value=1, max_value=10)
    
    if st.button("Predict"):
        prediction = predict_sleep_disorder(user_input)
        st.write(f"Predicted Sleep Disorder: {prediction}")

if __name__ == "__main__":
    main()