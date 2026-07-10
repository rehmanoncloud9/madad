@echo off
rem Madad Engine build (MinGW g++, C++14). ASCII only in this file: cmd
rem mis-parses non-ASCII bytes in batch scripts.
rem Usage: build.bat        (builds engine + tests)
rem        build.bat test   (builds, then runs the test suite)

setlocal
set SRC=src\core\crc32.cpp src\core\json.cpp src\io\loaders.cpp
set FLAGS=-std=c++14 -O2 -Wall -Wextra

if not exist build mkdir build

echo [build] madad_engine.exe
g++ %FLAGS% %SRC% src\cli\main.cpp -o build\madad_engine.exe
if errorlevel 1 exit /b 1

echo [build] engine_tests.exe
g++ %FLAGS% %SRC% tests\test_main.cpp -o build\engine_tests.exe
if errorlevel 1 exit /b 1

if "%1"=="test" (
    if not exist build\test_tmp mkdir build\test_tmp
    build\engine_tests.exe build\test_tmp
    exit /b %errorlevel%
)
echo done.
