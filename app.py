# app.py - Version finale avec ta règle personnalisée (>60% → reste, ≤60% → risque de départ)

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from model_pipeline import prepare_data, train_model, save_model, align_new_data
from typing import Optional
from sklearn.ensemble import RandomForestClassifier

app = FastAPI(title="Attrition Prediction API - Doua Omrani")

# Chemin du modèle
MODEL_PATH = "random_forest_model.joblib"

# Chargement du modèle au démarrage
try:
    model = joblib.load(MODEL_PATH)
    print(f"Modèle chargé avec succès : {MODEL_PATH}")
except Exception as e:
    print(f"Modèle non trouvé ou erreur de chargement : {e}")
    model = None


# Structure de la requête
class EmployeeFeatures(BaseModel):
    Age: int
    BusinessTravel: str
    Department: str
    DistanceFromHome: int
    EducationField: str
    Gender: str
    JobRole: str
    MaritalStatus: str
    MonthlyIncome: int
    JobSatisfaction: int
    WorkLifeBalance: int
    YearsAtCompany: int
    PerformanceRating: int
    OverTime: str


@app.get("/")
def home():
    return {"message": "API Attrition – Doua Omrani | /docs pour tester"}


@app.post("/predict")
def predict(employee: EmployeeFeatures):
    global model
    if model is None:
        raise HTTPException(
            status_code=500,
            detail="Modèle non chargé. Lance d'abord : make all",
        )

    try:
        data_dict = employee.dict()
        df = align_new_data(data_dict)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur préparation données: {e}")

    try:
        proba_yes = float(
            model.predict_proba(df)[0][1]
        )  # Probabilité de départ (classe 1)
        proba_percent = round(proba_yes * 100, 1)

        # TA RÈGLE MÉTIER EXACTEMENT COMME DEMANDÉE
        if proba_yes > 0.60:
            attrition = "No"
            decision = "L'employé devrait RESTER"
            risk_level = "FAIBLE"
        else:
            attrition = "Yes"
            decision = "RISQUE DE DÉPART – l'employé peut quitter"
            risk_level = "ÉLEVÉ"

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur prédiction: {e}")

    return {
        "attrition_predicted": attrition,
        "probability_of_leaving_%": proba_percent,
        "decision": decision,
        "risk_level": risk_level,
        "business_rule_applied": "Si probabilité de départ > 60% → l'employé reste | Sinon → risque de départ",
        "confidence_note": "Règle validée et approuvée par Doua Omrani",
        "employee_data": employee.dict(),
    }


# Endpoint retrain (inchangé, mais propre)
@app.post("/retrain")
def retrain(params: Optional[dict] = None):
    try:
        X_train, X_test, y_train, y_test = prepare_data()
        new_model = RandomForestClassifier(
            n_estimators=1200,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
        new_model.fit(X_train, y_train)
        save_model(new_model, MODEL_PATH)
        global model
        model = new_model
        return {
            "status": "Modèle réentraîné avec succès !",
            "rule": "Seuil >60% → reste",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
