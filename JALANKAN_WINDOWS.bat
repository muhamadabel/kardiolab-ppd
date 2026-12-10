@echo off
cd /d "%~dp0"

echo ============================================================
echo   KardioLab (Streamlit) - Skrining Risiko Penyakit Jantung
echo ============================================================

if not exist ".venv" (
    echo [1/2] Membuat virtual environment Python dan memasang dependensi...
    python -m venv .venv
    .venv\Scripts\python.exe -m pip install --upgrade pip -q
    .venv\Scripts\pip.exe install -r requirements.txt
)

echo [2/2] Menyalakan aplikasi Streamlit di http://127.0.0.1:8501 ...
.venv\Scripts\streamlit.exe run streamlit_app.py --server.port 8501
pause
