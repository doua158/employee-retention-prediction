# model_pipeline.py – VERSION MLFLOW 100% CONFORME ATELIER 5 (Doua 4DS8 2025)

import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score

def run_pipeline():
    # CONFIGURATION MLFLOW (comme dans l'atelier)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")           # Backend local SQLite
    mlflow.set_experiment("Attrition_Prediction_Doua_4DS8") # Nom de l'expérience

    # DÉBUT DE L'EXPÉRIENCE MLflow (tout sera loggé ici)
    with mlflow.start_run(run_name="RandomForest_Calibrated_v1"):
        
        print("Chargement du dataset...")
        df = pd.read_csv("data/WA_Fn-UseC_-HR-Employee-Attrition.csv", encoding="utf-8-sig")
        df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})
        df = pd.get_dummies(df, drop_first=True)

        X = df.drop("Attrition", axis=1)
        y = df["Attrition"]

        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        X_calib, X_test, y_calib, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

        # Scaling
        num_cols = ["Age", "DistanceFromHome", "MonthlyIncome", "YearsAtCompany"]
        scaler = StandardScaler()
        X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
        X_calib[num_cols] = scaler.transform(X_calib[num_cols])
        X_test[num_cols] = scaler.transform(X_test[num_cols])

        # PARAMÈTRES LOGGÉS DANS MLflow (objectif a)
        mlflow.log_param("n_estimators", 1000)
        mlflow.log_param("class_weight", "balanced_subsample")
        mlflow.log_param("calibration_method", "isotonic")
        mlflow.log_param("test_size", 0.3)
        mlflow.log_param("random_state", 42)

        print("Entraînement du modèle...")
        rf = RandomForestClassifier(
            n_estimators=1000,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)

        calibrated = CalibratedClassifierCV(rf, method="isotonic", cv="prefit")
        calibrated.fit(X_calib, y_calib)

        # MÉTRIQUES LOGGÉES (objectif a)
        y_pred = calibrated.predict(X_test)
        y_proba = calibrated.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("recall_class_1", recall)
        mlflow.log_metric("auc_roc", auc)

        print(f"Accuracy: {accuracy:.3f} | Recall: {recall:.3f} | AUC: {auc:.3f}")

        # ENREGISTREMENT DU MODÈLE DANS MLflow (objectif b)
        mlflow.sklearn.log_model(
            sk_model=calibrated,
            artifact_path="attrition_model",
            registered_model_name="Doua_Attrition_Model"  # Apparaîtra dans Model Registry
        )

        # Sauvegarde classique (pour Flask/FastAPI)
        joblib.dump(calibrated, "random_forest_model.joblib")
        joblib.dump(list(X_train.columns), "columns.pkl")
        joblib.dump(scaler, "scaler.pkl")

        print("\nMLFLOW : EXPÉRIENCE LOGGÉE + MODÈLE ENREGISTRÉ AVEC SUCCÈS !")
        print("Lance : make mlflow → pour voir l'interface à http://127.0.0.1:5001")

if __name__ == "__main__":
    run_pipeline()
