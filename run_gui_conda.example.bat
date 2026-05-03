@echo off
REM ============================================================
REM LLM Archive GUI launcher for Windows + Anaconda
REM Template version: safe to upload to GitHub.
REM
REM Usage:
REM   1. Copy this file and rename it to:
REM        run_gui_conda.local.bat
REM   2. Edit CONDA_ROOT and CONDA_ENV below.
REM   3. Double-click run_gui_conda.local.bat
REM
REM Do NOT put your personal local path version on GitHub.
REM ============================================================

setlocal

REM --- Change these two lines for your machine ---
set "CONDA_ROOT=C:\Path\To\anaconda3"
set "CONDA_ENV=llm_archive"

REM --- Usually no need to change below ---
cd /d "%~dp0"

echo [INFO] Project directory: %CD%

if not exist "5_app.py" (
    echo [ERROR] Cannot find 5_app.py in this directory.
    echo [HINT] Put this bat file in the project root folder.
    pause
    exit /b 1
)

if not exist "%CONDA_ROOT%\Scripts\activate.bat" (
    echo [ERROR] Cannot find conda activate script:
    echo         %CONDA_ROOT%\Scripts\activate.bat
    echo [HINT] Edit CONDA_ROOT in this bat file.
    pause
    exit /b 1
)

call "%CONDA_ROOT%\Scripts\activate.bat"
if errorlevel 1 (
    echo [ERROR] Failed to initialize conda.
    pause
    exit /b 1
)

call conda activate "%CONDA_ENV%"
if errorlevel 1 (
    echo [ERROR] Failed to activate conda environment: %CONDA_ENV%
    echo [HINT] Check the environment name, or create it with:
    echo        conda create -n %CONDA_ENV% python=3.11
    pause
    exit /b 1
)

echo [OK] Conda environment activated: %CONDA_ENV%
echo [INFO] Python:
python --version
where python

echo.
echo [INFO] Starting Streamlit GUI...
echo [INFO] Press Ctrl+C in this window to stop the server.
echo.

streamlit run 5_app.py --client.toolbarMode=minimal

echo.
echo [INFO] Streamlit stopped.
pause
