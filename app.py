import streamlit as st 
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_model():
    with open("student_lr_final_model.pkl", 'rb') as file:
        model, scaler, le = pickle.load(file)
    return model, scaler, le

def preprocess_input_data(data, scaler, le):
    data['Extracurricular Activities'] = le.transform([data['Extracurricular Activities']])[0]
    df = pd.DataFrame([data])
    return scaler.transform(df)

def predict_data(data):
    model, scaler, le = load_model()
    processed_data = preprocess_input_data(data, scaler, le)
    prediction = model.predict(processed_data)
    return prediction[0]

def main():
    st.set_page_config(page_title="Student Performance Predictor", layout="centered")
    st.title("Student Performance Predictor")
    st.write("Enter your study details to get a performance score prediction.")

    hours_studied = st.number_input("Hours Studied", min_value=1, max_value=10, value=5)
    previous_score = st.number_input("Previous Exam Score", min_value=40, max_value=100, value=70)
    extracurricular = st.selectbox("Extracurricular Activities", ['Yes', 'No'])
    sleep_hours = st.number_input("Sleep Hours", min_value=4, max_value=10, value=7)
    papers_solved = st.number_input("Sample Question Papers Practiced", min_value=0, max_value=10, value=5)

    if st.button("Predict Score"):
        user_data = {
            "Hours Studied": hours_studied,
            "Previous Scores": previous_score,
            "Extracurricular Activities": extracurricular,
            "Sleep Hours": sleep_hours,
            "Sample Question Papers Practiced": papers_solved
        }
        try:
            prediction = predict_data(user_data)
            st.success(f"Predicted Performance Index: {prediction:.2f}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

    st.markdown("---")
    st.caption("Made with ❤️ by Santanu")

if __name__ == "__main__":
    main()
