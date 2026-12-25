@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动《煤岩声发射/微震多方法定位与震源反演综合平台》...

set "PY_EXE="
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY_EXE=%USERPROFILE%\anaconda3\python.exe"
if "%PY_EXE%"=="" if exist "%USERPROFILE%\miniconda3\python.exe" set "PY_EXE=%USERPROFILE%\miniconda3\python.exe"
if "%PY_EXE%"=="" if exist "C:\ProgramData\anaconda3\python.exe" set "PY_EXE=C:\ProgramData\anaconda3\python.exe"

if not "%PY_EXE%"=="" (
    echo 使用 Python: "%PY_EXE%"
    "%PY_EXE%" -m streamlit run app.py --server.port 8501
    goto :end
)

where python >nul 2>nul
if %errorlevel%==0 (
    echo 使用系统 PATH 中的 python...
    python -m streamlit run app.py --server.port 8501
    goto :end
)

where py >nul 2>nul
if %errorlevel%==0 (
    echo 使用 Python 启动器 py -3...
    py -3 -m streamlit run app.py --server.port 8501
    goto :end
)

echo.
echo [提示] 未检测到本地 Python 环境。
echo 请先安装 Anaconda 或 Python 3.9+，并在本目录执行：
echo     pip install -r requirements.txt
echo     streamlit run app.py

:end
pause
