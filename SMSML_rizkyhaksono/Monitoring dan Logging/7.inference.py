"""
7.inference.py  (Kriteria 4 - Monitoring & Logging)
===================================================
Client inferensi yang menghasilkan trafik ke model lewat exporter, sehingga
metrik Prometheus/Grafana terisi secara live.

Alur: inference.py -> exporter (:8000 /predict) -> model server (/invocations)

Environment:
  EXPORTER_URL : endpoint /predict exporter (default http://localhost:8000/predict)
  N_REQUESTS   : jumlah request (default 200; 0 = tak terbatas / loop terus)
  SLEEP        : jeda antar request detik (default 0.5)

Menjalankan:
    python 7.inference.py
"""

import json
import os
import random
import time
import urllib.request

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(
    BASE_DIR, "..", "Membangun_model", "telco_preprocessing", "telco_test.csv"
)
DATA_PATH = os.environ.get("TEST_DATA", DEFAULT_DATA)
EXPORTER_URL = os.environ.get("EXPORTER_URL", "http://localhost:8000/predict")
N_REQUESTS = int(os.environ.get("N_REQUESTS", "200"))
SLEEP = float(os.environ.get("SLEEP", "0.5"))


def load_features():
    df = pd.read_csv(DATA_PATH)
    if "Churn" in df.columns:
        df = df.drop(columns=["Churn"])
    return df


def make_payload(df, batch_size=1):
    sample = df.sample(n=batch_size)
    return {
        "dataframe_split": {
            "columns": list(sample.columns),
            "data": sample.values.tolist(),
        }
    }


def send(payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        EXPORTER_URL, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def main():
    df = load_features()
    print(f"[inference] loaded {len(df)} rows from {DATA_PATH}")
    print(f"[inference] sending requests to {EXPORTER_URL}")

    i = 0
    while N_REQUESTS == 0 or i < N_REQUESTS:
        payload = make_payload(df, batch_size=random.randint(1, 5))
        try:
            status, body = send(payload)
            preds = body.get("predictions")
            lat = body.get("latency_s")
            lat_s = f"{lat:.4f}s" if isinstance(lat, (int, float)) else "n/a"
            print(f"[{i+1}] status={status} preds={preds} latency={lat_s}")
        except Exception as exc:
            print(f"[{i+1}] ERROR: {exc}")
        i += 1
        time.sleep(SLEEP)

    print("[inference] selesai.")


if __name__ == "__main__":
    main()
