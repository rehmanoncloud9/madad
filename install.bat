@echo off
rem Madad one-shot installer (Windows). ASCII only: cmd mis-parses non-ASCII
rem bytes in batch scripts.
rem
rem What it does: checks Python, creates a local venv, installs Python
rem dependencies, and verifies the Engine binary. Uninstall = delete this
rem folder. Nothing is written outside it except pip's cache.
rem
rem First search after install downloads the embedding model
rem (all-MiniLM-L6-v2, ~90 MB, one time, cached in %USERPROFILE%\.cache).

setlocal
cd /d "%~dp0"

echo [1/4] Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found on PATH. Install Python 3.10+ from
    echo https://www.python.org/downloads/ and check "Add python.exe to PATH".
    exit /b 1
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
    echo ERROR: Python 3.10 or newer is required.
    python --version
    exit /b 1
)

echo [2/4] Creating virtual environment (.venv)...
if not exist .venv (
    python -m venv .venv
    if errorlevel 1 exit /b 1
)

echo [3/4] Installing Python dependencies (this can take a few minutes)...
.venv\Scripts\python -m pip install --quiet --upgrade pip
.venv\Scripts\python -m pip install --quiet -r requirements.txt
if errorlevel 1 (
    echo ERROR: dependency install failed. Check your internet connection
    echo and re-run install.bat -- it resumes where it left off.
    exit /b 1
)

echo [4/4] Checking the search Engine binary...
if exist engine\build\madad_engine.exe goto engine_ok
where g++ >nul 2>&1
if errorlevel 1 (
    echo ERROR: engine\build\madad_engine.exe is missing and no g++ compiler
    echo was found. Either copy the prebuilt madad_engine.exe into
    echo engine\build\ or install MinGW g++ and re-run install.bat.
    exit /b 1
)
echo   building the Engine from source with g++...
pushd engine
call build.bat
popd
if not exist engine\build\madad_engine.exe exit /b 1
:engine_ok
echo.
echo Done. Next steps (see INSTALL.md):
echo   .venv\Scripts\activate
echo   python -m brain ingest "D:\path\to\course folder" --course MyCourse
echo   python -m brain query "your first search" --course MyCourse
echo   streamlit run gui/app.py     (graphical interface)
echo.
echo Optional: install Tesseract OCR to ingest image files
echo   (https://github.com/UB-Mannheim/tesseract/wiki, ~60 MB).
endlocal
