@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "APP_PYTHON=%USERPROFILE%\miniconda3\envs\edu_rag_bj30_py312\python.exe"
if not exist "%APP_PYTHON%" (
    echo Python environment not found: %APP_PYTHON%
    pause
    exit /b 1
)
pushd "%~dp0"
"%APP_PYTHON%" "%~dp0start_services.py" %*
set "APP_EXIT=%ERRORLEVEL%"
popd
if not "%APP_EXIT%"=="0" pause
endlocal & exit /b %APP_EXIT%