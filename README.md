# KardioLab — Aplikasi Web Skrining Risiko Penyakit Jantung

Deployment web dari model **Random Forest (Sesudah SMOTE)** hasil notebook Google Colab **Praktikum Penambangan Data (PPD) — Kelompok 4**.

Dirancang untuk kebutuhan skrining awal di poli/klinik serta edukasi pasien, dengan dukungan **mode hybrid**:
- **Mode FastAPI (`app.py`)**: melayani model `model/heart_rf_model.joblib` via REST API (`/api/predict`, `/api/predict-batch`, `/api/model-info`).
- **Mode Deploy Statis (GitHub Pages / Vercel / Cloudflare Pages)**: menjalankan ekspor **300 pohon keputusan Random Forest + StandardScaler + OneHotEncoder** (`static/model/rf_model.json`) dengan presisi `float32` — **selisih probabilitas `0.0` terhadap `scikit-learn`** pada seluruh 184 data uji, tanpa *cold start*.

---

## Cara Menjalankan dari ZIP (Demo Lokal)

### 1 Klik
- **macOS**: Ekstrak ZIP, lalu jalankan `JALANKAN_MAC.command` (atau `bash JALANKAN_MAC.command`).
- **Windows**: Ekstrak ZIP, lalu klik ganda `JALANKAN_WINDOWS.bat`.

### Manual via Terminal
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Buka **`http://127.0.0.1:8000`** di browser.

---

## Ringkasan Model Terpilih

- **Algoritma:** Random Forest (`n_estimators=300`, `random_state=42`, pasca-SMOTE)
- **Dataset:** Heart Failure Prediction — Kaggle (`fedesoriano`, 918 pasien, 11 fitur klinis)
- **Evaluasi Data Uji (184 pasien):**
  - Accuracy: **89,13%**
  - Precision: **90,20%**
  - Recall: **90,20%**
  - F1-Score: **90,20%**
  - ROC-AUC: **0,9406**
  - 5-Fold Cross-Validation: **87,19% (± 2,24%)**
- **Referensi:** Mahmud et al. (2023), *"Cardiac Failure Forecasting Based on Clinical Data Using a Lightweight Machine Learning Metamodel"*, *Diagnostics* 13(15):2540.

---

## Opsi Deploy Online

1. **GitHub Pages (Statis, Nol Cold-Start):** publish folder `static/` — inferensi 300 pohon Random Forest berjalan langsung di browser (< 2 ms).
2. **Render (Python FastAPI):** gunakan file `render.yaml` bawaan proyek.
3. **Hugging Face Spaces / Docker (Python FastAPI):** gunakan `Dockerfile` bawaan proyek (port `7860`).
