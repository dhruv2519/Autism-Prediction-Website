import streamlit as st
import pandas as pd
import numpy as np
import pickle

# --- LOAD MODELS AND ENCODERS ---
try:
    with open('autism_model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)

    with open('encoders.pkl', 'rb') as encoder_file:
        encoders = pickle.load(encoder_file)

except FileNotFoundError:
    st.error("Model or encoder files not found. Make sure 'autism_model.pkl' and 'encoders.pkl' are in the same directory.")
    st.stop()
except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()

# --- APP LAYOUT ---
st.title("🧩 Autism Spectrum Disorder (ASD) Prediction")
st.write("Please provide the following information to predict the likelihood of Autism Spectrum Disorder (ASD).")

# --- USER INPUT ---
user_data = {}
st.sidebar.header("User Input Features")

# AQ-10 Questions (1 for 'Yes', 0 for 'No')
st.sidebar.subheader("AQ-10 Questions (1 for 'Yes', 0 for 'No')")
for i in range(1, 11):
    user_data[f'A{i}_Score'] = st.sidebar.selectbox(f'A{i} Score', (0, 1))

# Age
user_data['age'] = st.sidebar.number_input("Age (in years)", min_value=0, max_value=100, value=25)

# Gender
gender_encoder = encoders['gender']
gender_options = gender_encoder.classes_
user_data['gender'] = st.sidebar.selectbox("Gender", options=gender_options)

# Ethnicity
ethnicity_encoder = encoders['ethnicity']
ethnicity_options = ethnicity_encoder.classes_
user_data['ethnicity'] = st.sidebar.selectbox("Ethnicity", options=ethnicity_options)

# Jaundice (as in model: 'jaundice')
jaundice_encoder = encoders['jaundice']
jaundice_options = jaundice_encoder.classes_
user_data['jaundice'] = st.sidebar.selectbox("Jaundice at birth?", options=jaundice_options)

# Autism in family (as in model: 'austim')
austim_encoder = encoders['austim']
austim_options = austim_encoder.classes_
user_data['austim'] = st.sidebar.selectbox("Autism in family?", options=austim_options)

# Country of Residence (as in model: 'contry_of_res')
country_encoder = encoders['contry_of_res']
country_options = country_encoder.classes_
user_data['contry_of_res'] = st.sidebar.selectbox("Country of Residence", options=country_options)

# Used app before
used_app_encoder = encoders['used_app_before']
used_app_options = used_app_encoder.classes_
user_data['used_app_before'] = st.sidebar.selectbox("Used the app before?", options=used_app_options)

# AQ-10 Test Result
user_data['result'] = st.sidebar.number_input("AQ-10 Test Result (Score)", min_value=0, max_value=10, value=5)

# Relation
relation_encoder = encoders['relation']
relation_options = relation_encoder.classes_
user_data['relation'] = st.sidebar.selectbox("Relation", options=relation_options)

# --- PREDICTION ---
if st.sidebar.button("Predict"):
    try:
        input_df = pd.DataFrame([user_data])

        # --- ENCODE CATEGORICAL FEATURES ---
        for col in encoders:
            if col in input_df.columns:
                le = encoders[col]
                input_df[col] = le.transform(input_df[col])

        # --- HANDLE OUTLIERS ---
        age_median = 27.0
        if input_df['age'][0] < 4 or input_df['age'][0] > 64:
            input_df['age'] = age_median

        result_median = 6.0
        if input_df['result'][0] < 4 or input_df['result'][0] > 9:
            input_df['result'] = result_median

        # --- ENSURE COLUMN ORDER ---
        final_columns = [f'A{i}_Score' for i in range(1, 11)] + \
                        ['age', 'gender', 'ethnicity', 'jaundice', 'austim',
                         'contry_of_res', 'used_app_before', 'result', 'relation']
        input_df = input_df[final_columns]

        # --- MAKE PREDICTION ---
        prediction = model.predict(input_df)
        prediction_proba = model.predict_proba(input_df)

        # --- DISPLAY RESULT ---
        st.subheader("Prediction Result")
        prediction_class = "Yes" if prediction[0] == 1 else "No"

        if prediction_class == "Yes":
            st.error(f"🚨 The model predicts **{prediction_class}**, the individual is likely to have ASD.")
        else:
            st.success(f"✅ The model predicts **{prediction_class}**, the individual is not likely to have ASD.")

        st.subheader("Prediction Probability")
        st.write(f"Probability of **No ASD**: {prediction_proba[0][0]:.2f}")
        st.write(f"Probability of **Yes ASD**: {prediction_proba[0][1]:.2f}")

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
