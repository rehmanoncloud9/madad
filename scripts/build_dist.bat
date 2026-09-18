@echo off
rem =============================================================================
rem Madad 2.0 — Distribution Builder (Batch wrapper)
rem Invokes scripts\build_dist.py
rem =============================================================================
cd /d "%~dp0\.."
python scripts\build_dist.py %*
if errorlevel 1 (
    echo.
    echo [ERROR] Distribution build failed. See output above.
    pause
    exit /b 1
)
