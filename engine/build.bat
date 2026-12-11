@echo off
rem Madad Engine build (MinGW g++, C++14). ASCII only in this file: cmd
rem mis-parses non-ASCII bytes in batch scripts.
rem Usage: build.bat        (builds engine + tests + benchmarks)
rem        build.bat test   (builds, then runs the test suite)
rem        build.bat bench  (builds, then runs the keyword benchmark)

setlocal
set SRC=src\core\crc32.cpp src\core\json.cpp src\io\loaders.cpp src\io\course_cache.cpp src\retrieval\tokenizer.cpp src\retrieval\keyword.cpp src\retrieval\hybrid.cpp src\retrieval\rerank.cpp src\retrieval\sample.cpp src\vector\common.cpp src\vector\kdtree.cpp src\vector\lsh.cpp src\vector\hnsw.cpp src\vocab\trie.cpp src\vocab\vocabulary.cpp src\graph\concept_graph.cpp src\assess\weakness.cpp
set FLAGS=-std=c++14 -O2 -msse2 -mfpmath=sse -static -Wall -Wextra

if not exist build mkdir build

echo [build] madad_engine.exe
g++ %FLAGS% %SRC% src\cli\main.cpp -o build\madad_engine.exe
if errorlevel 1 exit /b 1

echo [build] engine_tests.exe
g++ %FLAGS% %SRC% tests\test_main.cpp -o build\engine_tests.exe
if errorlevel 1 exit /b 1

echo [build] bench_keyword.exe
g++ %FLAGS% %SRC% benchmarks\bench_keyword.cpp -o build\bench_keyword.exe
if errorlevel 1 exit /b 1

echo [build] bench_vector.exe
g++ %FLAGS% %SRC% benchmarks\bench_vector.cpp -o build\bench_vector.exe
if errorlevel 1 exit /b 1

echo [build] bench_vocab.exe
g++ %FLAGS% %SRC% benchmarks\bench_vocab.cpp -o build\bench_vocab.exe
if errorlevel 1 exit /b 1

echo [build] bench_load.exe
g++ %FLAGS% %SRC% benchmarks\bench_load.cpp -o build\bench_load.exe
if errorlevel 1 exit /b 1

if "%1"=="test" (
    if not exist build\test_tmp mkdir build\test_tmp
    build\engine_tests.exe build\test_tmp
    exit /b %errorlevel%
)
if "%1"=="bench" (
    build\bench_keyword.exe %2 %3 %4
    exit /b %errorlevel%
)
echo done.
