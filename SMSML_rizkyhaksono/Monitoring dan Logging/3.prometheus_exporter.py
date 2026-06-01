"""
3.prometheus_exporter.py  (Kriteria 4 - Monitoring & Logging)
=============================================================
Prometheus exporter + middleware untuk model Telco Churn yang sedang di-serve.

Arsitektur:
    inference.py  ->  exporter (:8000 /predict)  ->  model server (/invocations)
                          |
                          +--> /metrics  (di-scrape oleh Prometheus)

Exporter ini:
  * Mengekspos >=12 metrik Prometheus di http://<host>:8000/metrics
  * Menyediakan endpoint /predict yang meneruskan request ke model server,
    mengukur latency, menghitung prediksi per kelas, dan mencatat error.
  * Thread latar belakang memperbarui metrik sistem (CPU/RAM/disk) tiap 2 detik
    serta memeriksa kesehatan model server (churn_model_up).

Environment:
  MODEL_URL    : endpoint /invocations model server
                 (default: http://host.docker.internal:5005/invocations)
  EXPORTER_PORT: port exporter (default 8000)

Menjalankan:
    python 3.prometheus_exporter.py
"""

import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import psutil
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

MODEL_URL = os.environ.get("MODEL_URL", "http://host.docker.internal:5005/invocations")
EXPORTER_PORT = int(os.environ.get("EXPORTER_PORT", "8000"))

# --------------------------------------------------------------------------- #
# Definisi metrik (>=12 series berbeda)                                        #
# --------------------------------------------------------------------------- #
HTTP_REQUESTS = Counter(
    "churn_http_requests_total",
    "Total HTTP request yang diterima exporter",
    ["method", "endpoint", "http_status"],
)
REQUEST_LATENCY = Histogram(
    "churn_request_latency_seconds",
    "Latency request prediksi (detik)",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
PREDICTIONS = Counter(
    "churn_predictions_total",
    "Total prediksi per kelas",
    ["predicted_class"],
)
PREDICTION_ERRORS = Counter(
    "churn_prediction_errors_total",
    "Total error saat memanggil model server",
)
MODEL_UP = Gauge("churn_model_up", "Status model server (1=up, 0=down)")
CPU_USAGE = Gauge("churn_cpu_usage_percent", "Penggunaan CPU (%)")
RAM_USAGE = Gauge("churn_ram_usage_percent", "Penggunaan RAM (%)")
RAM_USED_BYTES = Gauge("churn_ram_used_bytes", "RAM terpakai (bytes)")
DISK_USAGE = Gauge("churn_disk_usage_percent", "Penggunaan disk (%)")
INFERENCE_DURATION = Gauge(
    "churn_inference_duration_seconds", "Durasi inferensi terakhir (detik)"
)
LAST_PROBA = Gauge(
    "churn_last_prediction_proba", "Probabilitas/kelas prediksi terakhir"
)
THROUGHPUT = Gauge("churn_throughput_rps", "Throughput request per detik (rolling)")

MODEL_UP.set(0)

_req_times = []
_req_lock = threading.Lock()


def _record_request_time():
    now = time.time()
    with _req_lock:
        _req_times.append(now)
        cutoff = now - 10
        while _req_times and _req_times[0] < cutoff:
            _req_times.pop(0)
        THROUGHPUT.set(len(_req_times) / 10.0)


def call_model(payload: dict):
    """Teruskan payload ke model server /invocations, kembalikan (status, body)."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        MODEL_URL, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _system_metrics_loop():
    """Perbarui metrik sistem & cek kesehatan model server secara periodik."""
    while True:
        try:
            CPU_USAGE.set(psutil.cpu_percent(interval=None))
            vm = psutil.virtual_memory()
            RAM_USAGE.set(vm.percent)
            RAM_USED_BYTES.set(vm.used)
            DISK_USAGE.set(psutil.disk_usage("/").percent)
            try:
                health_url = MODEL_URL.replace("/invocations", "/ping")
                req = urllib.request.Request(health_url, method="GET")
                with urllib.request.urlopen(req, timeout=3) as r:
                    MODEL_UP.set(1 if r.status == 200 else 0)
            except Exception:
                MODEL_UP.set(0)
        except Exception as exc:  # pragma: no cover - defensif
            print(f"[system_metrics] error: {exc}")
        time.sleep(2)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence default logging
        return

    def _send(self, code, body=b"", content_type="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        if self.path == "/metrics":
            output = generate_latest()
            HTTP_REQUESTS.labels("GET", "/metrics", "200").inc()
            self._send(200, output, CONTENT_TYPE_LATEST)
        elif self.path in ("/health", "/"):
            HTTP_REQUESTS.labels("GET", self.path, "200").inc()
            self._send(200, b'{"status":"ok"}')
        else:
            HTTP_REQUESTS.labels("GET", self.path, "404").inc()
            self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        if self.path != "/predict":
            HTTP_REQUESTS.labels("POST", self.path, "404").inc()
            self._send(404, b'{"error":"not found"}')
            return

        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            HTTP_REQUESTS.labels("POST", "/predict", "400").inc()
            self._send(400, b'{"error":"invalid json"}')
            return

        _record_request_time()
        start = time.time()
        try:
            with REQUEST_LATENCY.time():
                status, result = call_model(payload)
            duration = time.time() - start
            INFERENCE_DURATION.set(duration)

            preds = result.get("predictions", result) if isinstance(result, dict) else result
            if isinstance(preds, list):
                for p in preds:
                    label = "churn" if int(round(float(p))) == 1 else "no_churn"
                    PREDICTIONS.labels(predicted_class=label).inc()
                    LAST_PROBA.set(float(p))

            HTTP_REQUESTS.labels("POST", "/predict", str(status)).inc()
            body = json.dumps({"predictions": preds, "latency_s": duration}).encode()
            self._send(200, body)
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            PREDICTION_ERRORS.inc()
            MODEL_UP.set(0)
            HTTP_REQUESTS.labels("POST", "/predict", "502").inc()
            self._send(502, json.dumps({"error": str(exc)}).encode())


def main():
    threading.Thread(target=_system_metrics_loop, daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", EXPORTER_PORT), Handler)
    print(f"[exporter] /metrics & /predict listening on :{EXPORTER_PORT}")
    print(f"[exporter] forwarding predictions to {MODEL_URL}")
    server.serve_forever()


if __name__ == "__main__":
    main()
