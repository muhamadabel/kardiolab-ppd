#!/bin/bash
set -e
cd "$(dirname "$0")"

echo "============================================================"
echo "  KardioLab (Streamlit) — Skrining Risiko Penyakit Jantung"
echo "============================================================"

if [ ! -d ".venv" ]; then
  echo "[1/2] Membuat virtual environment Python & memasang dependensi..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip -q
  .venv/bin/pip install -r requirements.txt
fi

echo "[2/2] Menyalakan aplikasi Streamlit di http://127.0.0.1:8501 ..."
.venv/bin/streamlit run streamlit_app.py --server.port 8501
