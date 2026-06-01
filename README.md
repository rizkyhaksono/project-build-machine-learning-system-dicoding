# SMSML — Membangun Sistem Machine Learning (rizkyhaksono)

Proyek akhir kelas **Membangun Sistem Machine Learning** Dicoding, dataset
**Telco Customer Churn**, dikerjakan untuk tingkat **Advanced (Bintang 5)** pada
keempat kriteria.

## Peta direktori

| Path | Kriteria | Keterangan |
|---|---|---|
| `Eksperimen_SML_rizkyhaksono/` | 1 | Repo eksperimen: notebook manual + `automate_*.py` + GitHub Actions preprocessing |
| `SMSML_rizkyhaksono/Membangun_model/` | 2 | `modelling.py` (autolog lokal) + `modelling_tuning.py` (tuning + manual logging + DagsHub) |
| `Workflow-CI/` | 3 | Repo CI: MLflow Project + GitHub Actions (re-train, build & push Docker image) |
| `SMSML_rizkyhaksono/Monitoring dan Logging/` | 4 | Exporter Prometheus + Grafana + alerting + inference |
| `SMSML_rizkyhaksono/` | — | Isi ZIP submission (lihat `RUNBOOK.md`) |
| `RUNBOOK.md` | — | **Panduan langkah-demi-langkah** (akun, push, secrets, screenshot) |

## Mulai cepat

Baca **`RUNBOOK.md`** — berisi semua perintah dan langkah manual (membuat repo
GitHub, akun DagsHub & Docker Hub, memasang secrets, dan mengambil screenshot)
yang tidak bisa diotomatisasi.

## Stack & versi

Python 3.12 · mlflow 2.19.0 · scikit-learn 1.5.2 · pandas 2.2.3 · Prometheus ·
Grafana · Docker. Seluruh perintah MLflow memakai `--env-manager local`
(tanpa conda).

## Status verifikasi lokal

- ✅ Kriteria 1: notebook tereksekusi penuh; `automate_rizkyhaksono.py` menghasilkan
  `telco_preprocessing/`.
- ✅ Kriteria 2: `modelling_tuning.py` berjalan (GridSearchCV), metrik & artefak tercatat.
- ✅ Kriteria 3: `mlflow run` MLProject menghasilkan artefak `model/` lengkap.
- ⏳ Build-docker (K3) & stack monitoring (K4) butuh Docker Desktop aktif —
  perintah ada di `RUNBOOK.md`.
