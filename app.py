import streamlit as st
import pandas as pd
import joblib

# Load saved objects
model = joblib.load('titanic_model.pkl')
scaler = joblib.load('scaler.pkl')
pca = joblib.load('pca.pkl')
features = joblib.load('features.pkl')

st.title("🚢 Titanic Survival Prediction App")

# User Inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", min_value=0, max_value=100, value=30)
sibsp = st.number_input("Siblings/Spouses", 0, 8, 0)
parch = st.number_input("Parents/Children", 0, 6, 0)
fare = st.number_input("Fare", min_value=0.0, value=32.0)
embarked = st.selectbox("Embarked", ["S", "C", "Q"])

# Convert input to DataFrame
input_data = pd.DataFrame({
    'pclass': [pclass],
    'age': [age],
    'sibsp': [sibsp],
    'parch': [parch],
    'fare': [fare],
    'sex_male': [1 if sex == "male" else 0],
    'embarked_Q': [1 if embarked == "Q" else 0],
    'embarked_S': [1 if embarked == "S" else 0]
})

# Ensure correct feature order
for col in features:
    if col not in input_data.columns:
        input_data[col] = 0

input_data = input_data[features]

# Prediction
if st.button("Predict Survival"):
    scaled_data = scaler.transform(input_data)
    pca_data = pca.transform(scaled_data)
    prediction = model.predict(pca_data)[0]

    if prediction == 1:
        st.success("🎉 Passenger Survived")
    else:
        st.error("❌ Passenger Did Not Survive")
