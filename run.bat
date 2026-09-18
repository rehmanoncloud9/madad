@echo off
rem =========================================================================
rem Madad 2.0 — Desktop Launcher (One-Click Launch)
rem TRD: TRD-MADAD-2.0 / FR-008
rem =========================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

rem 1. Check Python Runtime
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found on PATH.
    echo Please install Python 3.10+ from https://www.python.org/
    pause
    exit /b 1
)

set "PYTHON_EXE=python"
if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
)

rem 2. Verify C++ Engine Binary
if not exist "engine\build\madad_engine.exe" (
    echo [INFO] Building C++ Engine binary...
    where g++ >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] engine\build\madad_engine.exe is missing and g++ was not found.
        pause
        exit /b 1
    )
    pushd engine
    call build.bat
    popd
    if not exist "engine\build\madad_engine.exe" (
        echo [ERROR] Failed to compile engine\build\madad_engine.exe
        pause
        exit /b 1
    )
)

rem 3. Ensure required runtime packages (Streamlit)
%PYTHON_EXE% -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing GUI dependencies...
    %PYTHON_EXE% -m pip install --quiet streamlit
)

rem 4. Launch Streamlit Server in background
set "PORT=8501"
rem Launch Streamlit process in background
start /b "" %PYTHON_EXE% -m streamlit run gui/app.py --server.port=%PORT% --server.headless=true --server.address=127.0.0.1 --browser.serverAddress=127.0.0.1 > "data\engine_query.log" 2>&1

rem Give the server a brief moment to bind to the port
timeout /t 2 /nobreak >nul

rem 5. Open in Desktop Application Mode (Chromium/Edge --app)
rem This strips browser chrome, tabs, and address bar, giving a native desktop app window.
set "APP_URL=http://localhost:%PORT%"

if exist "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" (
    start "" "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" --app="%APP_URL%" --window-size=1240,840
    exit /b 0
)
if exist "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe" (
    start "" "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe" --app="%APP_URL%" --window-size=1240,840
    exit /b 0
)
if exist "%ProgramFiles%\Google\Chrome\Application\chrome.exe" (
    start "" "%ProgramFiles%\Google\Chrome\Application\chrome.exe" --app="%APP_URL%" --window-size=1240,840
    exit /b 0
)
if exist "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe" (
    start "" "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe" --app="%APP_URL%" --window-size=1240,840
    exit /b 0
)

rem Fallback to default browser if no Chromium-based browser is located
start "" "%APP_URL%"
exit /b 0
