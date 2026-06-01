# Monitoring dan Logging (Kriteria 4 — Advanced)

Stack: **model serving** → **exporter Prometheus** → **Prometheus** → **Grafana**
(visualisasi ≥10 metrik + 3 alerting).

## Isi

| File | Fungsi |
|---|---|
| `2.prometheus.yml` | Konfigurasi scrape Prometheus (job `telco_churn_exporter`). |
| `3.prometheus_exporter.py` | Exporter + proxy `/predict` yang mengekspos **12 metrik** di `:8000/metrics` (di-map ke host `:8001` via compose). |
| `7.inference.py` | Client yang mengirim trafik ke exporter → model `/invocations`. |
| `Dockerfile.exporter` | Image untuk exporter. |
| `docker-compose.yml` | exporter + Prometheus + Grafana. |
| `grafana/provisioning/` | Datasource, dashboard `dashboard-rizkyhaksono` (12 panel), 3 alert rule. |
| `1.bukti_serving.jpg` | (diisi) bukti model serving. |
| `4.bukti monitoring Prometheus/` | (diisi) ≥3 screenshot metrik Prometheus. |
| `5.bukti monitoring Grafana/` | (diisi) ≥10 screenshot metrik Grafana. |
| `6.bukti alerting Grafana/` | (diisi) 3 rules + 3 notifikasi. |

## 12 metrik yang diekspos

`churn_http_requests_total`, `churn_request_latency_seconds` (histogram),
`churn_predictions_total{predicted_class}`, `churn_prediction_errors_total`,
`churn_model_up`, `churn_cpu_usage_percent`, `churn_ram_usage_percent`,
`churn_ram_used_bytes`, `churn_disk_usage_percent`,
`churn_inference_duration_seconds`, `churn_last_prediction_proba`,
`churn_throughput_rps`.

## 3 alert (Grafana-managed, ter-provision)

1. **High CPU Usage** — `churn_cpu_usage_percent > 80`
2. **High Request Latency p95** — p95 `churn_request_latency_seconds` > 1s
3. **Model Server Down** — `churn_model_up < 1`

## Menjalankan

Lihat bagian Kriteria 4 pada `../../RUNBOOK.md`. Ringkas:
```bash
docker run -d --name telco-model -p 5005:8080 rizkyhaksono/telco-churn-model:latest
docker compose up -d --build
EXPORTER_URL="http://localhost:8001/predict" N_REQUESTS=300 SLEEP=0.3 python 7.inference.py
# Exporter di host :8001 (container :8000). Prometheus :9090 · Grafana :3000 (admin/admin)
```
