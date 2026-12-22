@echo off
REM Start the ScamShield web app (opens in your browser at http://localhost:8501)
cd /d "%~dp0"
if not exist "scamshield\config.py" goto missing
where python >nul 2>nul && (set PY=python) || (set PY=py)
echo Checking ScamShield...
%PY% -m scamshield.check_models --check-only
if not errorlevel 1 goto start
echo.
echo Setup is needed on this computer. Running it now, this needs internet...
call "%~dp0setup.bat" auto
if errorlevel 1 exit /b 1
:start
%PY% -m streamlit run app.py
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
