# RUNBOOK — Submission Proyek Akhir MSML (rizkyhaksono)

Panduan langkah-demi-langkah untuk menyelesaikan submission **Membangun Sistem
Machine Learning** tingkat **Advanced (Bintang 5)** dengan dataset Telco Customer
Churn. Semua kode sudah dibuat & diverifikasi lokal di repositori ini; langkah di
bawah adalah yang **harus Anda lakukan sendiri** (butuh akun/kredensial/screenshot).

> Username dipakai di mana-mana: **rizkyhaksono** (GitHub, DagsHub, Docker Hub).

---

## 0. Prasyarat satu kali

```bash
# dari root proyek
python3 -m venv .venv
source .venv/bin/activate
pip install mlflow==2.19.0 dagshub prometheus-client psutil \
            scikit-learn==1.5.2 pandas==2.2.3 numpy==1.26.4 joblib==1.4.2 matplotlib==3.10.8 \
            jupyter nbconvert requests
```

Pastikan **Docker Desktop berjalan** (untuk Kriteria 3 build-docker & Kriteria 4 monitoring).

---

## 1. Kriteria 1 — Eksperimen (repo `Eksperimen_SML_rizkyhaksono`)

Sudah jadi & terverifikasi (notebook tereksekusi penuh, preprocessing menghasilkan
`telco_preprocessing/`).

**Yang harus Anda lakukan:**
1. Buat repo GitHub **Public** bernama `Eksperimen_SML_rizkyhaksono`.
2. Push isi folder `Eksperimen_SML_rizkyhaksono/`:
   ```bash
   cd Eksperimen_SML_rizkyhaksono
   git init && git add . && git commit -m "Kriteria 1: eksperimen Telco Churn"
   git branch -M main
   git remote add origin https://github.com/rizkyhaksono/Eksperimen_SML_rizkyhaksono.git
   git push -u origin main
   ```
3. Buka tab **Actions** → workflow **Automated Preprocessing** akan jalan otomatis
   (atau klik **Run workflow**). Pastikan minimal **satu run berhasil** (hijau).
4. Salin URL repo ke `SMSML_rizkyhaksono/Eksperimen_SML_rizkyhaksono.txt`.

---

## 2. Kriteria 2 — Model (folder `SMSML_rizkyhaksono/Membangun_model`)

### 2a. Basic (lokal, autolog) — untuk `screenshoot_dashboard.jpg`
```bash
# terminal 1: jalankan MLflow Tracking UI
mlflow server --host 127.0.0.1 --port 5000
# terminal 2:
cd SMSML_rizkyhaksono/Membangun_model
python modelling.py
```
Buka http://127.0.0.1:5000 → buka run **random_forest_autolog** →
**screenshot halaman run/daftar experiment** → simpan sebagai `screenshoot_dashboard.jpg`.

### 2b. Advanced (online ke DagsHub) — untuk `screenshoot_artifak.jpg`
1. Buat akun di https://dagshub.com, buat repo `telco-churn-mlflow`.
2. Ambil token: DagsHub → Settings → Tokens.
3. Jalankan:
   ```bash
   export DAGSHUB_USER_TOKEN=<token-anda>
   cd SMSML_rizkyhaksono/Membangun_model
   python modelling_tuning.py
   ```
4. Buka DagsHub → repo → **Experiments** → run tuning → tab **Artifacts**.
   Pastikan ada folder `model/` (MLmodel, conda.yaml, model.pkl, python_env.yaml,
   requirements.txt) + `training_confusion_matrix.png`, `metric_info.json`,
   `estimator.html`, `roc_curve.png`.
5. **Screenshot panel artifacts** → simpan sebagai `screenshoot_artifak.jpg`.
6. `DagsHub.txt` sudah berisi tautan repo DagsHub (perbarui jika nama repo berbeda).

> Catatan: `modelling_tuning.py --local` bisa dipakai untuk uji coba tanpa DagsHub
> (mengarah ke MLflow lokal 127.0.0.1:5000).

---

## 3. Kriteria 3 — CI (repo `Workflow-CI`)

### 3a. Verifikasi lokal (opsional, butuh Docker)
```bash
cd Workflow-CI/MLProject
mlflow run . --env-manager local
RUN_ID=$(python -c "import mlflow; mlflow.set_tracking_uri('file:./mlruns'); r=mlflow.search_runs(order_by=['start_time DESC'],max_results=1); print(r.loc[0,'run_id'])")
mlflow models build-docker -m "runs:/$RUN_ID/model" -n rizkyhaksono/telco-churn-model:latest --env-manager local
```

### 3b. Yang harus Anda lakukan
1. Buat akun Docker Hub (rizkyhaksono) + **Personal Access Token**
   (Account Settings → Security → New Access Token).
2. Buat repo GitHub **Public** `Workflow-CI`, push isi folder `Workflow-CI/`.
3. Di repo GitHub: **Settings → Secrets and variables → Actions → New repository secret**:
   - `DOCKERHUB_USERNAME` = `rizkyhaksono`
   - `DOCKERHUB_TOKEN` = token Docker Hub
4. Tab **Actions** → workflow **CI - MLflow Project** jalan otomatis pada push
   (atau Run workflow). Pastikan **hijau** sampai step **Push Docker Image**.
5. Cek image muncul di https://hub.docker.com/r/rizkyhaksono/telco-churn-model
6. Salin URL repo ke `SMSML_rizkyhaksono/Workflow-CI.txt`.

---

## 4. Kriteria 4 — Monitoring & Logging (folder `Monitoring dan Logging`)

Pastikan Docker Desktop berjalan.

```bash
cd "SMSML_rizkyhaksono/Monitoring dan Logging"

# 1) Serve model (pilih salah satu):
#    A. dari image hasil Kriteria 3:
docker run -d --name telco-model -p 5005:8080 rizkyhaksono/telco-churn-model:latest
#    B. atau mlflow serve dari run lokal:
# mlflow models serve -m "runs:/<RUN_ID>/model" -p 5005 --env-manager local --host 0.0.0.0

# 2) Naikkan stack monitoring (exporter + Prometheus + Grafana):
docker compose up -d --build

# 3) Hasilkan trafik agar metrik terisi:
EXPORTER_URL="http://localhost:8001/predict" N_REQUESTS=300 SLEEP=0.3 python 7.inference.py
# Catatan: exporter dipetakan ke host port 8001 (lihat docker-compose.yml) karena
# port 8000 kerap dipakai layanan lain (mis. Portainer). Di Prometheus, exporter
# tetap di-scrape sebagai "exporter:8000" lewat jaringan internal compose.
```

**Screenshot yang harus diambil:**

| File / folder | Cara |
|---|---|
| `1.bukti_serving.jpg` | Terminal `docker run`/`mlflow serve` yang menampilkan model listening. |
| `4.bukti monitoring Prometheus/` (≥3) | http://localhost:9090 → Query metrik `churn_http_requests_total`, `churn_cpu_usage_percent`, `churn_ram_usage_percent`, dst → screenshot tiap metrik. |
| `5.bukti monitoring Grafana/` (≥10) | http://localhost:3000 (admin/admin) → dashboard **dashboard-rizkyhaksono** (sudah ter-provision, 12 panel) → screenshot ≥10 panel. **Nama dashboard wajib memuat `rizkyhaksono`** (sudah otomatis). |
| `6.bukti alerting Grafana/` (3 rules + 3 notif) | Alerting → Alert rules: **High CPU Usage**, **High Request Latency p95**, **Model Server Down** sudah ter-provision. Screenshot tiap rule (`1.rules_*`) + screenshot notifikasi saat firing (`2.notifikasi_*`). Untuk memicu: hentikan model (`docker stop telco-model`) → **Model Server Down** akan firing. |

> Catatan port: image hasil `build-docker` melayani di **8080** dalam container
> (di-map ke host **5005**). Exporter membaca `MODEL_URL=http://host.docker.internal:5005/invocations`.

---

## 5. Menyusun ZIP submission

Struktur akhir `SMSML_rizkyhaksono/` (lihat juga `README.md`):
```
SMSML_rizkyhaksono/
├── Eksperimen_SML_rizkyhaksono.txt   # tautan repo Kriteria 1
├── Membangun_model/                   # Kriteria 2 (+ 2 screenshot)
├── Workflow-CI.txt                    # tautan repo Kriteria 3
└── Monitoring dan Logging/            # Kriteria 4 (+ screenshot di folder bukti)
```

Zip **isi** folder (jangan ZIP-in-ZIP):
```bash
cd SMSML_rizkyhaksono && zip -r ../SMSML_rizkyhaksono.zip . -x '*/__pycache__/*'
```

---

## Checklist Advanced (Bintang 5)

- [ ] K1: notebook manual (loading+EDA+preprocessing) ✔, `automate_*.py` ✔, GitHub Actions preprocessing **berhasil 1×**
- [ ] K2: autolog lokal (`modelling.py`) ✔, tuning + manual logging + DagsHub online + **≥2 artefak ekstra** (`modelling_tuning.py`) ✔, 2 screenshot
- [ ] K3: folder MLProject ✔, CI berhasil + **build-docker push ke Docker Hub** ✔, secrets terpasang
- [ ] K4: serving ✔, Prometheus ≥3 metrik ✔, Grafana **≥10 metrik** ✔, **3 alerting** ✔, dashboard bernama `rizkyhaksono`
