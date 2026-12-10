#!/bin/bash
set -e
cd "$(dirname "$0")"

echo "============================================================"
echo "  KardioLab — Skrining Risiko Penyakit Jantung (PPD Kel. 4)"
echo "============================================================"

if [ ! -d ".venv" ]; then
  echo "[1/2] Membuat virtual environment Python & memasang dependensi..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip -q
  .venv/bin/pip install -r requirements.txt
fi

echo "[2/2] Menyalakan server web di http://127.0.0.1:8000 ..."
(sleep 2 && open "http://127.0.0.1:8000") &
.venv/bin/python app.py
