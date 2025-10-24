# eda_and_prep.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1️⃣ Importation du dataset
file_path = r"C:\Users\pc\Desktop\GMC DS\Cours\Streamlit\Streamlit Checkpoint 2\Financial_inclusion_dataset.csv"

print("Chargement du dataset...")
df = pd.read_csv(file_path)
print("✅ Dataset chargé avec succès !\n")

# 2️⃣ Exploration de base
print("Aperçu des données :")
print(df.head())
print("\nInformations générales :")
print(df.info())
print("\nValeurs manquantes :")
print(df.isnull().sum())

# 3️⃣ Nettoyage des données
print("\nNettoyage des données...")
# Supprimer la colonne identifiant (inutile pour la prédiction)
if 'uniqueid' in df.columns:
    df = df.drop(columns=['uniqueid'])
df = df.drop_duplicates()
df = df.dropna()  # Supprime les lignes avec valeurs manquantes

# 4️⃣ Détection et traitement simplifié des outliers (exemple)
# Ici, on supprime les valeurs extrêmes sur les colonnes numériques
for col in df.select_dtypes(include=np.number).columns:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df = df[(df[col] >= lower) & (df[col] <= upper)]

# 5️⃣ Encodage des variables catégorielles
print("\nEncodage des variables catégorielles...")
label_encoders = {}
for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# 6️⃣ Séparation des variables
# Remplace "bank_account" si le nom de la colonne cible est différent
target = "bank_account"
X = df.drop(columns=[target])
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 7️⃣ Entraînement du modèle
print("\nEntraînement du modèle...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 8️⃣ Évaluation
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Modèle entraîné avec succès ! Accuracy = {acc:.2f}")
print("\nRapport de classification :")
print(classification_report(y_test, y_pred))

# 9️⃣ Sauvegarde du modèle et des encoders
joblib.dump(model, "financial_inclusion_model.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")

print("\n💾 Modèle et encoders sauvegardés avec succès !")
print("Fichiers créés : financial_inclusion_model.pkl & label_encoders.pkl")
