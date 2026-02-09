# app_flask.py
from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Chargement du modèle et des objets
model = joblib.load("random_forest_model.joblib")
columns = joblib.load("columns.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        try:
            data = {
                "Age": int(request.form["age"]),
                "BusinessTravel": request.form["travel"],
                "Department": request.form["dept"],
                "DistanceFromHome": int(request.form["distance"]),
                "EducationField": request.form["education"],
                "Gender": request.form["gender"],
                "JobRole": request.form["jobrole"],
                "MaritalStatus": request.form["marital"],
                "MonthlyIncome": int(request.form["income"]),
                "JobSatisfaction": int(request.form["satisfaction"]),
                "WorkLifeBalance": int(request.form["balance"]),
                "YearsAtCompany": int(request.form["years"]),
                "PerformanceRating": int(request.form["rating"]),
                "OverTime": request.form["overtime"],
            }

            df = pd.DataFrame([data])
            df = pd.get_dummies(df, drop_first=True)

            # Alignement parfait des colonnes
            for col in columns:
                if col not in df.columns:
                    df[col] = 0
            df = df.reindex(columns=columns, fill_value=0)

            # Scaling
            num_cols = ["Age", "DistanceFromHome", "MonthlyIncome", "YearsAtCompany"]
            df[num_cols] = scaler.transform(df[num_cols])

            # PRÉDICTION FINALE (probabilité varie vraiment !)
            proba = model.predict_proba(df)[0][1] * 100
            proba_pct = round(proba, 1)

            if proba_pct <= 40:
                result = "RISQUE TRÈS FAIBLE"
                color = "#10b981"
                reco = "Employé fidèle et motivé. Tout est parfait !"
                confetti = True
            elif proba_pct <= 60:
                result = "RISQUE MODÉRÉ"
                color = "#f59e0b"
                reco = "Surveiller l’employé. Peut-être un point salarial ou télétravail ?"
                confetti = False
            else:
                result = "RISQUE ÉLEVÉ DE DÉPART"
                color = "#ef4444"
                reco = "ACTION URGENTE : Augmentation, promotion, télétravail, formation..."
                confetti = False

            return render_template("index.html", result=result, proba=proba_pct, color=color, reco=reco, confetti=confetti)

        except Exception as e:
            return render_template("index.html", error=f"Erreur : {str(e)}")

    return render_template("index.html")

if __name__ == "__main__":
    print("Lancement du serveur → http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
