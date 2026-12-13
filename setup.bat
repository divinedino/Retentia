@echo off
echo ============================================================
echo  ChurnPredictor - Setup Script
echo ============================================================
echo.
echo [1/3] Creating virtual environment...
python -m venv venv
echo.
echo [2/3] Activating and installing dependencies...
call venv\Scripts\activate
pip install -r requirements.txt
echo.
echo [3/3] Done! To start the app, run:
echo     venv\Scripts\activate
echo     streamlit run app.py
echo.
pause
