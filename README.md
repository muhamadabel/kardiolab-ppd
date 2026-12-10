# KardioLab — Aplikasi Web Streamlit Skrining Risiko Penyakit Jantung

Deployment web berbasis **Streamlit** dari model **Random Forest (Sesudah SMOTE)** hasil notebook Google Colab **Praktikum Penambangan Data (PPD) — Kelompok 4**.

---

## Cara Menjalankan Aplikasi dari ZIP (Demo UAS)

Pastikan **Python 3.10–3.12** terpasang di laptop demo.

### Cara Cepat (1 Klik)
- **macOS**: Ekstrak ZIP, lalu klik ganda `JALANKAN_MAC.command` (atau jalankan `bash JALANKAN_MAC.command` di Terminal).
- **Windows**: Ekstrak ZIP, lalu klik ganda `JALANKAN_WINDOWS.bat`.

### Cara Manual (Terminal / Command Prompt)
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```
Aplikasi terbuka otomatis di **`http://localhost:8501`**.

> **Anti-Error Versi `scikit-learn`:** Model terlatih tersedia di `model/heart_rf_model.joblib`. Jika laptop demo memakai versi `scikit-learn` berbeda, `streamlit_app.py` otomatis melatih ulang Random Forest dari `data/heart.csv` dalam ±1 detik.

---

## Deploy Online Gratis ke Streamlit Community Cloud

1. Buka **[share.streamlit.io](https://share.streamlit.io)** dan login dengan akun GitHub (`muhamadabel`).
2. Klik **Create app** → **Deploy a public app from GitHub**.
3. Pilih:
   - **Repository:** `muhamadabel/kardiolab-ppd`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
4. Klik **Deploy!** — dalam ±2 menit aplikasi Streamlit live di URL publik `https://...streamlit.app`.

---

## Ringkasan Model Terpilih (Sesuai Google Colab)

- **Model Terpilih:** Random Forest (`n_estimators=300`, `random_state=42`, dilatih pada data latih hasil **SMOTE**)
- **Dataset:** Kaggle Heart Failure Prediction (`fedesoriano`, 918 pasien, 11 fitur klinis)
- **Evaluasi Data Uji (184 pasien):**
  - **Accuracy:** `89,13%` (tertinggi dari 6 model)
  - **Precision:** `90,20%`
  - **Recall:** `90,20%`
  - **F1-Score:** `90,20%`
  - **ROC-AUC:** `0,9406`
  - **5-Fold Cross-Validation:** `87,19% (± 2,24%)`
- **Referensi Ilmiah:** Mahmud et al. (2023), *"Cardiac Failure Forecasting Based on Clinical Data Using a Lightweight Machine Learning Metamodel"*, *Diagnostics* 13(15):2540.
