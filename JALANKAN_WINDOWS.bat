@echo off
cd /d "%~dp0"

echo ============================================================
echo   KardioLab - Skrining Risiko Penyakit Jantung (PPD Kel. 4)
echo ============================================================

if not exist ".venv" (
    echo [1/2] Membuat virtual environment Python dan memasang dependensi...
    python -m venv .venv
    .venv\Scripts\python.exe -m pip install --upgrade pip -q
    .venv\Scripts\pip.exe install -r requirements.txt
)

echo [2/2] Menyalakan server web di http://127.0.0.1:8000 ...
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
.venv\Scripts\python.exe app.py
pause
