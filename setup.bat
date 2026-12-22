@echo off
REM ScamShield one-time setup for Windows: installs libraries and checks the models.
cd /d "%~dp0"
if not exist "scamshield\config.py" goto missing
where python >nul 2>nul && (set PY=python) || (set PY=py)
echo Using: %PY%
%PY% --version
%PY% -m pip install --upgrade pip
%PY% -m pip install -r requirements.txt
if errorlevel 1 (
  echo Full install failed - installing core packages without screenshot OCR...
  %PY% -m pip install pandas "numpy>=1.26" scipy scikit-learn==1.7.2 xgboost joblib openpyxl matplotlib seaborn wordcloud "streamlit>=1.50" google-genai Pillow
)
%PY% -m scamshield.check_models
if errorlevel 1 (
  echo.
  echo Setup did NOT finish. Read the error above.
  pause
  exit /b 1
)
echo.
if "%~1"=="auto" exit /b 0
echo Setup finished. Double-click run_app.bat to start ScamShield.
pause
exit /b 0

:missing
echo.
echo ERROR: the "scamshield" folder is missing next to this file.
echo This folder is: "%CD%"
echo.
echo Right-click ScamShield.zip, choose "Extract All" and pick a new, empty folder.
echo Then run setup.bat and run_app.bat from inside the extracted folder.
echo.
pause
exit /b 1
