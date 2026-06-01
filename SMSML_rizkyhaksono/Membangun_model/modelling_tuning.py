"""
modelling_tuning.py  (Kriteria 2 - Skilled/Advanced)
====================================================
Melatih model Telco Churn dengan **hyperparameter tuning (GridSearchCV)** dan
**manual logging** ke MLflow. Pada tingkat Advanced, tracking dilakukan secara
**online ke DagsHub** dan menambahkan artefak di luar yang dicakup autolog:

    * training_confusion_matrix.png   (confusion matrix manual)
    * metric_info.json                (seluruh metrik evaluasi dalam JSON)
    * estimator.html                  (representasi HTML estimator terbaik)
    * roc_curve.png                   (kurva ROC - artefak tambahan ke-4)

Cara pakai
----------
Online (Advanced - butuh token DagsHub):
    export DAGSHUB_USER_TOKEN=<token-anda>
    python modelling_tuning.py                 # otomatis konek ke DagsHub

Lokal (verifikasi tanpa DagsHub):
    mlflow server --host 127.0.0.1 --port 5000
    python modelling_tuning.py --local
"""

import argparse
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # backend non-interaktif (aman di server/CI)
import matplotlib.pyplot as plt

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.utils import estimator_html_repr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "telco_preprocessing")
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts_tmp")

# --- Konfigurasi DagsHub (Advanced) ---------------------------------------
DAGSHUB_REPO_OWNER = os.environ.get("DAGSHUB_REPO_OWNER", "rizkyhaksono")
DAGSHUB_REPO_NAME = os.environ.get("DAGSHUB_REPO_NAME", "telco-churn-mlflow")
EXPERIMENT_NAME = "Telco Churn - Tuning (manual logging)"


def load_dataset():
    train = pd.read_csv(os.path.join(DATA_DIR, "telco_train.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "telco_test.csv"))
    X_train, y_train = train.drop(columns=["Churn"]), train["Churn"]
    X_test, y_test = test.drop(columns=["Churn"]), test["Churn"]
    return X_train, X_test, y_train, y_test


def setup_tracking(local: bool):
    """Sambungkan ke DagsHub (online) atau MLflow lokal (verifikasi)."""
    if local:
        uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
        mlflow.set_tracking_uri(uri)
        print(f"[tracking] LOCAL -> {uri}")
    else:
        # dagshub.init mengatur MLFLOW_TRACKING_URI + kredensial otomatis.
        # Pastikan DAGSHUB_USER_TOKEN sudah di-export agar tidak prompt browser.
        import dagshub

        dagshub.init(
            repo_owner=DAGSHUB_REPO_OWNER,
            repo_name=DAGSHUB_REPO_NAME,
            mlflow=True,
        )
        print(f"[tracking] DAGSHUB -> {mlflow.get_tracking_uri()}")
    mlflow.set_experiment(EXPERIMENT_NAME)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local",
        action="store_true",
        help="gunakan MLflow lokal (127.0.0.1:5000) alih-alih DagsHub",
    )
    args = parser.parse_args()

    setup_tracking(args.local)
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test = load_dataset()

    # Autolog tetap dinyalakan; child run tuning juga tercatat otomatis.
    # Namun checklist Advanced dipenuhi lewat MANUAL LOGGING di bawah.
    mlflow.sklearn.autolog(log_models=False, disable=False, silent=True)

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [8, 16, None],
        "min_samples_split": [2, 5],
        "class_weight": [None, "balanced"],
    }

    with mlflow.start_run(run_name="rf_gridsearch_tuning") as run:
        # Tampilkan username Dicoding pada kolom "Created by" di MLflow/DagsHub UI.
        mlflow.set_tag("mlflow.user", "rizkyhaksono")
        grid = GridSearchCV(
            estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
            param_grid=param_grid,
            scoring="f1",
            cv=5,
            n_jobs=-1,
            verbose=1,
        )
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_

        # ---- Manual logging: parameter terbaik ----
        mlflow.log_params(grid.best_params_)
        mlflow.log_param("cv_folds", 5)
        mlflow.log_param("scoring", "f1")
        mlflow.log_metric("best_cv_f1", grid.best_score_)

        # ---- Manual logging: metrik evaluasi di test set ----
        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)[:, 1]
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
        }
        mlflow.log_metrics(metrics)

        # ---- Log model (struktur model/: MLmodel, conda.yaml, model.pkl,
        #      python_env.yaml, requirements.txt) ----
        input_example = X_train.head(5)
        signature = mlflow.models.infer_signature(X_train, best_model.predict(X_train))
        mlflow.sklearn.log_model(
            sk_model=best_model,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
        )

        # ===== Artefak tambahan (Advanced: minimal 2 di luar autolog) =====
        # 1) Confusion matrix (dibuat manual, tidak mengandalkan autolog)
        cm_path = os.path.join(ARTIFACT_DIR, "training_confusion_matrix.png")
        disp = ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, display_labels=["No Churn", "Churn"], cmap="Blues"
        )
        disp.ax_.set_title("Confusion Matrix - Best RandomForest")
        plt.tight_layout()
        plt.savefig(cm_path, dpi=120)
        plt.close()
        mlflow.log_artifact(cm_path)

        # 2) metric_info.json
        metric_path = os.path.join(ARTIFACT_DIR, "metric_info.json")
        with open(metric_path, "w") as f:
            json.dump(
                {**metrics, "best_params": grid.best_params_, "best_cv_f1": grid.best_score_},
                f,
                indent=2,
            )
        mlflow.log_artifact(metric_path)

        # 3) estimator.html
        html_path = os.path.join(ARTIFACT_DIR, "estimator.html")
        with open(html_path, "w") as f:
            f.write(estimator_html_repr(best_model))
        mlflow.log_artifact(html_path)

        # 4) ROC curve (artefak tambahan ke-4)
        roc_path = os.path.join(ARTIFACT_DIR, "roc_curve.png")
        RocCurveDisplay.from_predictions(y_test, y_proba)
        plt.title("ROC Curve - Best RandomForest")
        plt.tight_layout()
        plt.savefig(roc_path, dpi=120)
        plt.close()
        mlflow.log_artifact(roc_path)

        # Simpan model terbaik juga ke disk lokal (opsional, untuk inference).
        joblib.dump(best_model, os.path.join(ARTIFACT_DIR, "best_model.pkl"))

        print(f"\nRun ID        : {run.info.run_id}")
        print(f"Best params   : {grid.best_params_}")
        print("Test metrics  :")
        for k, v in metrics.items():
            print(f"  {k:10s}: {v:.4f}")


if __name__ == "__main__":
    main()
