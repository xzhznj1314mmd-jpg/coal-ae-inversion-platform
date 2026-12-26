@echo off
cd /d "%~dp0"
echo Starting Coal AE Multi-Method Localization and Inversion Platform...

if exist "%USERPROFILE%\anaconda3\python.exe" (
    "%USERPROFILE%\anaconda3\python.exe" -m streamlit run app.py --server.port 8501
    goto :done
)
if exist "%USERPROFILE%\miniconda3\python.exe" (
    "%USERPROFILE%\miniconda3\python.exe" -m streamlit run app.py --server.port 8501
    goto :done
)
if exist "C:\ProgramData\anaconda3\python.exe" (
    "C:\ProgramData\anaconda3\python.exe" -m streamlit run app.py --server.port 8501
    goto :done
)

where python >nul 2>nul
if not errorlevel 1 (
    python -m streamlit run app.py --server.port 8501
    goto :done
)

where py >nul 2>nul
if not errorlevel 1 (
    py -3 -m streamlit run app.py --server.port 8501
    goto :done
)

echo [ERROR] Python not found. Please install Anaconda or Python 3.9+ and run:
echo     pip install -r requirements.txt
echo     streamlit run app.py

:done
pause
