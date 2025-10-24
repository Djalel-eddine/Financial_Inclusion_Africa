# app.py

import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 1️⃣ Charger le modèle et les encoders
model = joblib.load("financial_inclusion_model.pkl")
label_encoders = joblib.load("label_encoders.pkl")

st.set_page_config(page_title="Financial Inclusion Predictor", layout="centered")
# Amélioration visuelle
st.markdown(
    """
    <style>
        div.block-container {padding-top: 2rem;}
        h1 {color: #2E8B57;}
        .stSuccess, .stInfo {font-size: 18px;}
    </style>
    """,
    unsafe_allow_html=True
)

st.title("💰 Financial Inclusion in Africa")
st.write("Prédisez si une personne possède ou non un compte bancaire en fonction de ses caractéristiques démographiques.")

# 2️⃣ Créer les champs d'entrée
# ⚠️ Adapte les noms selon les colonnes de ton dataset !
country = st.selectbox("Pays", ["Kenya", "Rwanda", "Tanzania", "Uganda"])
year = st.selectbox("Année", [2016, 2017, 2018])
location_type = st.selectbox("Type de zone", ["Urban", "Rural"])
cellphone_access = st.selectbox("Accès à un téléphone portable", ["Yes", "No"])
household_size = st.number_input("Taille du foyer", min_value=1, max_value=20, value=3)
age_of_respondent = st.slider("Âge du répondant", 16, 100, 30)
gender_of_respondent = st.selectbox("Genre du répondant", ["Male", "Female"])
relationship_with_head = st.selectbox("Relation avec le chef de ménage", ["Head of Household", "Spouse", "Child", "Parent", "Other relative", "Other non-relatives"])
marital_status = st.selectbox("Statut matrimonial", ["Married/Living together", "Divorced/Separated", "Widowed", "Single/Never Married"])
education_level = st.selectbox("Niveau d'éducation", ["No formal education", "Primary education", "Secondary education", "Tertiary education", "Vocational/Specialised training", "Other/Dont know"])
job_type = st.selectbox("Type d'emploi", ["Self employed", "Government Dependent", "Formally employed Private", "Informally employed", "Farming and Fishing", "Remittance Dependent", "No Income", "Other Income", "Dont Know/Refuse to answer"])

# 3️⃣ Rassembler les données utilisateur
input_data = pd.DataFrame({
    'country': [country],
    'year': [year],
    'location_type': [location_type],
    'cellphone_access': [cellphone_access],
    'household_size': [household_size],
    'age_of_respondent': [age_of_respondent],
    'gender_of_respondent': [gender_of_respondent],
    'relationship_with_head': [relationship_with_head],
    'marital_status': [marital_status],
    'education_level': [education_level],
    'job_type': [job_type]
})

# 4️⃣ Encodage identique à celui du training
for col in input_data.columns:
    if col in label_encoders:
        input_data[col] = label_encoders[col].transform(input_data[col])

# 5️⃣ Bouton de validation
if st.button("🔍 Prédire"):
    # Faire la prédiction
    prediction = model.predict(input_data)
    proba = model.predict_proba(input_data)[0][1] * 100  # Probabilité d’avoir un compte

    # Déterminer le résultat
    result = "✅ Possède un compte bancaire" if prediction[0] == 1 else "❌ Ne possède pas de compte bancaire"

    # Afficher le résultat
    st.subheader("Résultat de la prédiction :")
    st.success(result)

    # Afficher la probabilité
    st.info(f"🔹 Probabilité d’avoir un compte bancaire : {proba:.2f}%")
