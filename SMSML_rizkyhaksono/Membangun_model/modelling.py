"""
modelling.py  (Kriteria 2 - Basic)
==================================
Melatih RandomForest pada dataset Telco Churn yang sudah dipreprocessing dan
mencatat seluruh artefak ke MLflow Tracking UI LOKAL (http://127.0.0.1:5000)
menggunakan autolog.

Jalankan:
    mlflow server --host 127.0.0.1 --port 5000      # terminal 1
    python modelling.py                              # terminal 2
"""

import os

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Tracking UI lokal (boleh di-override via env saat verifikasi otomatis).
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "Telco Churn - Basic (autolog)"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "telco_preprocessing")


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    mlflow.sklearn.autolog()

    train = pd.read_csv(os.path.join(DATA_DIR, "telco_train.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "telco_test.csv"))
    X_train, y_train = train.drop(columns=["Churn"]), train["Churn"]
    X_test, y_test = test.drop(columns=["Churn"]), test["Churn"]

    with mlflow.start_run(run_name="random_forest_autolog") as run:
        # Tampilkan username Dicoding pada kolom "Created by" di MLflow UI
        # (default-nya memakai username OS, mis. "sarana3").
        mlflow.set_tag("mlflow.user", "rizkyhaksono")
        model = RandomForestClassifier(
            n_estimators=200, max_depth=16, random_state=42, n_jobs=-1
        )
        model.fit(X_train, y_train)
        # Memanggil metrik di test set memicu autolog mencatat metrik evaluasi
        # (accuracy/precision/recall/f1) beserta metric_info.json.
        acc = model.score(X_test, y_test)
        mlflow.log_metric("test_accuracy", acc)
        print(f"Run ID       : {run.info.run_id}")
        print(f"Tracking URI : {TRACKING_URI}")
        print(f"Test accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
