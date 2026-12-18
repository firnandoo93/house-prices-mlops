# House Prices MLOps — End-to-End ML Pipeline & Monitoring

Proyek implementasi **MLOps end-to-end** untuk prediksi harga rumah menggunakan dataset **Kaggle: House Prices - Advanced Regression Techniques**. Model dibangun dengan pipeline modular Python, dilacak dan diberi versi menggunakan **MLflow**, disajikan melalui **FastAPI**, dibungkus **Docker Compose**, serta dipantau menggunakan **Structured Logging (JSON)**, **Prometheus**, **Grafana**, dan laporan **Data Drift**.

---

## 1. Tujuan Model & Pemilihan Dataset

- **Dataset:** [House Prices - Advanced Regression Techniques (Kaggle)](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) (`data/train.csv`, berisi `1.460` data rumah dan `81` kolom dengan target `SalePrice`).
- **Rentang Target (`SalePrice`):** `$34,900` – `$755,000` (rata-rata `$180,921`).
- **Tujuan:** Memprediksi harga jual rumah (`SalePrice` dalam USD) melalui layanan API yang siap produksi, tervalidasi, memiliki kontrol versi (*promote* & *rollback*), dan terpantau performanya secara *real-time*.

### Pemilihan 10 Fitur Utama
Dari 79 fitur yang tersedia di `train.csv`, dipilih **10 fitur numerik terbaik** yang memiliki **0 nilai kosong (`NA = 0`)** dan korelasi kuat/relevan terhadap `SalePrice`, sehingga input API tetap ringkas namun akurat:

| No | Fitur | Deskripsi | Aturan Validasi |
|---|---|---|---|
| 1 | `OverallQual` | Kualitas material & bangunan keseluruhan | `1 – 10` |
| 2 | `GrLivArea` | Luas ruang tinggal di atas tanah (sq ft) | `> 0` |
| 3 | `GarageArea` | Luas garasi (sq ft) | `>= 0` (rumah tanpa garasi bernilai `0`) |
| 4 | `TotalBsmtSF` | Total luas basement (sq ft) | `>= 0` (rumah tanpa basement bernilai `0`) |
| 5 | `1stFlrSF` | Luas lantai 1 (sq ft) | `> 0` |
| 6 | `FullBath` | Jumlah kamar mandi utama | `>= 0` |
| 7 | `TotRmsAbvGrd` | Total ruangan di atas tanah (selain kamar mandi) | `>= 1` |
| 8 | `YearBuilt` | Tahun rumah dibangun | `1800 – 2030` |
| 9 | `YearRemodAdd` | Tahun renovasi terakhir | `1800 – 2030` |
| 10 | `LotArea` | Luas tanah keseluruhan (sq ft) | `> 0` |

### Metrik & Alasan Batas Quality Gate
- **Metrik Evaluasi:** **MAE** (*Mean Absolute Error*), **RMSE** (*Root Mean Squared Error*), dan **R²**.
- **Batas Quality Gate:** `max_mae: 25000` (`$25,000`), diatur di [`config.yaml`](config.yaml).
- **Alasan:** Dengan rata-rata harga rumah sekitar `$180,921`, batas kesalahan rata-rata maksimal `$25,000` (~13,8% dari rata-rata harga) memastikan model yang terlalu dangkal atau buruk otomatis ditolak (*raise `QualityGateError`*) sebelum masuk ke Model Registry.

---

## 2. Arsitektur Sistem

```mermaid
flowchart LR
  T["src/ Pipeline<br/>validasi + train + quality gate"] -->|params, metrics, model| M["MLflow<br/>Tracking & Registry :5001"]
  M -->|load @champion| A["FastAPI (api)<br/>:8000"]
  C["Client / traffic.py"] -->|POST /predict| A
  P["Prometheus<br/>:9090"] -->|scrape /metrics| A
  G["Grafana<br/>:3000"] -->|query| P
  A -->|log JSON| L["docker compose logs"]
  L --> D["scripts/drift_report.py<br/>PSI + KS Test"]
```

### Struktur Proyek
```text
house-prices-mlops/
├── config.yaml                  # Konfigurasi terpusat (model, data, batas quality gate, MLflow)
├── requirements.txt             # Daftar dependency Python dengan versi terkunci (==)
├── Dockerfile                   # Multi-stage image FastAPI (python:3.11-slim)
├── docker-compose.yml           # Orkestrasi 4 service: mlflow, api, prometheus, grafana
├── data/
│   └── train.csv                # Dataset Kaggle House Prices
├── src/
│   ├── config.py                # Loader konfigurasi YAML + override env var
│   ├── data.py                  # Load, validasi skema/isi, train-test split + log JSON
│   ├── evaluate.py              # Hitung MAE, RMSE, R2 & Quality Gate
│   ├── registry.py              # Helper MLflow Model Registry & reload API
│   └── train.py                 # Pipeline training end-to-end + log JSON + MLflow
├── app/
│   ├── logging_config.py        # Formatter log terstruktur (1 baris JSON per event)
│   ├── schemas.py               # Validasi input/output Pydantic (termasuk alias 1stFlrSF)
│   ├── model_loader.py          # Memuat model @champion langsung dari MLflow Registry
│   ├── metrics.py               # Definisi metrik Prometheus (request, latency, USD, GrLivArea)
│   └── main.py                  # Endpoint /health, /predict, /metrics, /admin/reload
├── scripts/
│   ├── smoke_test.py            # Pengujian cepat kesehatan API, /predict (200 & 422), /metrics
│   ├── promote.py               # Promosi @challenger -> @champion jika MAE lebih baik
│   ├── rollback.py              # Rollback @champion -> @previous tanpa build ulang image
│   ├── traffic.py               # Simulasi trafik live & drift ke API
│   └── drift_report.py          # Analisis data drift (KS test + PSI) dari CSV atau log JSON
├── monitoring/
│   ├── prometheus/              # prometheus.yml & alerts.yml (ErrorRate, Latency, DriftGrLivArea)
│   └── grafana/                 # Provisioning datasource & dashboard JSON (harga-rumah.json)
└── docs/
    └── screenshots/             # Gambar bukti pengujian untuk README
```

### Daftar Layanan & Port
| Service | Alamat Lokal | Fungsi |
|---|---|---|
| **FastAPI (API)** | `http://localhost:8000/docs` | Serving prediksi (`/predict`), `/health`, `/metrics` |
| **MLflow UI** | `http://localhost:5001` | Experiment tracking (`prediksi-harga-rumah`) & Model Registry (`house-prices`) |
| **Prometheus** | `http://localhost:9090` | Pengumpul metrik (`/metrics`) & evaluasi aturan alert |
| **Grafana** | `http://localhost:3000/d/harga-rumah` | Dashboard monitoring real-time (tanpa login untuk mode lihat) |

---

## 3. Cara Menjalankan dari Nol

### Prasyarat
- **Docker Desktop** terpasang dan sedang berjalan.
- **Python 3.11**.

### Langkah 1 — Siapkan Virtual Environment (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```
*(Untuk macOS/Linux: gunakan `python3.11 -m venv .venv` dan `source .venv/bin/activate`.)*

### Langkah 2 — Nyalakan Semua Service via Docker Compose
```powershell
docker compose up -d --build
docker compose ps
```
Pastikan ke-4 service (`mlflow`, `api`, `prometheus`, `grafana`) berstatus **Up**.

### Langkah 3 — Latih Model & Uji Quality Gate
```powershell
# Run 1: Model baseline -> lolos quality gate -> otomatis menjadi v1 (@champion)
python -m src.train

# Run 2: Eksperimen hyperparameter -> menjadi v2 (@challenger)
python -m src.train --n-estimators 200 --max-features 0.5

# Run 3: Contoh model dangkal -> ditolak quality gate (status FAILED di MLflow)
python -m src.train --max-depth 2
```

### Langkah 4 — Promosi, Smoke Test, dan Rollback
```powershell
# Bandingkan v2 vs v1, promosikan jika MAE lebih baik, dan reload API
python scripts/promote.py

# Cek API sehat, validasi 200/422, dan metrik tersedia
python scripts/smoke_test.py

# Uji rollback ke versi sebelumnya (@previous)
python scripts/rollback.py --reason "latihan rollback"
```

### Langkah 5 — Simulasi Trafik, Cek Log JSON, Grafana, & Drift Report
```powershell
# Kirim trafik normal (+ 5% input invalid untuk memicu status 422)
python scripts/traffic.py --scenario live --n 300 --invalid 0.05

# Lihat contoh log JSON terstruktur dari container API
docker compose logs api --no-log-prefix --tail 5

# Kirim trafik skenario drift (GrLivArea digeser) untuk melihat alert & grafik drift
python scripts/traffic.py --scenario drift --n 600 --rate 5

# Ekstrak log API dan buat laporan drift (PSI + KS test)
docker compose logs api --no-log-prefix > logs/api.jsonl
python scripts/drift_report.py --current logs/api.jsonl --no-model
```

### Menghentikan Layanan
```powershell
docker compose down
```
*(Gunakan `docker compose down` tanpa `-v` agar data MLflow, Prometheus, dan Grafana tetap tersimpan.)*

---

## 4. Bukti Pengujian (Screenshot)

1. **MLflow Experiments (`Ready` & `Failed`) & Model Registry (`house-prices` `@champion`):**
   ![MLflow Experiments](docs/screenshots/01-mlflow-experiments.png)
   ![MLflow Model Registry](docs/screenshots/02-mlflow-registry.png)
2. **Smoke Test, Promote & Rollback:**
   ![Smoke Test](docs/screenshots/03-smoke-test.png)
   ![Promote Model](docs/screenshots/04-promote-model.png)
   ![Rollback Model](docs/screenshots/05-rollback-model.png)
3. **Swagger UI (`POST /predict`) & `/health`:**
   ![Swagger Predict](docs/screenshots/06-swagger-predict.png)
   ![Swagger Health](docs/screenshots/07-swagger-health.png)
4. **Structured Log JSON (`docker compose logs api` & terminal training):**
   ![API JSON Logs](docs/screenshots/08-api-json-logs.png)
   ![Training JSON Logs](docs/screenshots/09-training-json-logs.png)
5. **Dashboard Grafana & Prometheus Alerts:**
   ![Grafana Dashboard](docs/screenshots/10-grafana-dashboard.png)
   ![Prometheus Alerts](docs/screenshots/11-prometheus-alerts.png)
6. **Laporan Data Drift (`drift_report.py`):**
   ![Laporan Data Drift](docs/screenshots/12-drift-report.png)

---

## 5. Rencana Pengembangan Jika Masuk Produksi Sungguhan

Jika sistem ini dijalankan di lingkungan produksi sungguhan, hal-hal yang akan ditambahkan adalah:
1. **Keamanan Endpoint Admin:** Melindungi endpoint `/admin/reload` dengan autentikasi token/API key atau membatasinya hanya pada jaringan internal agar tidak dapat dipicu sembarang pihak.
2. **Penyimpanan Skala Produksi:** Mengganti SQLite pada MLflow menjadi database terkelola seperti PostgreSQL dan menyimpan artifact model di *object storage* (seperti S3/GCS) agar lebih andal dan mudah di-backup.
3. **Notifikasi Alert Otomatis:** Menghubungkan Prometheus Alertmanager ke kanal tim seperti Slack atau email agar tim langsung mendapat peringatan saat *error rate* tinggi, *latency* melambat, atau *data drift* terdeteksi.
4. **Retraining Terjadwal & Data Versioning:** Menjadwalkan pipeline `src.train` secara berkala (misalnya mingguan atau otomatis saat `drift_report.py` mengembalikan exit code `1`) serta menerapkan *data versioning* (seperti DVC) untuk melacak perubahan dataset dari waktu ke waktu.
