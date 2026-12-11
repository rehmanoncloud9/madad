# Development

[Home](../../README.md) / Guide

## Set up

You need Windows, Python 3.10 or newer, and MinGW `g++` with C++14.

```powershell
pip install -r requirements.txt
```

```powershell
engine\build.bat test
```

```powershell
python -m brain.studio
```

| Option | Does |
|---|---|
| `--port 8770` | Uses another port |
| `--data-dir path` | Uses another data folder, good for trying things |
| `--no-open` | Does not open a window |

## What is not in the repository

| Missing | Without it | Put it in |
|---|---|---|
| MiniLM | Notes cannot be read | The Hugging Face cache: `sentence-transformers/all-MiniLM-L6-v2` |
| Qwen2.5 1.5B Instruct, `.gguf` | Ask falls back to exact sentences; most quiz making stops | `data/models/slm/` |
| `llama-server.exe` | The same | `data/models/slm/` |
| Tesseract | Windows OCR is used for scans | Optional |
| Anybody's notes | An empty sky | Add your own |

Studio itself never downloads anything.

## Layout

| Folder | Holds |
|---|---|
| `brain/` | Python: reading, learning, teaching, the server |
| `brain/tests/` | Python tests |
| `engine/` | C++: search, tests, benchmarks |
| `web/` | The interface. No build step; three.js is in `web/vendor` |
| `evaluation/` | Test questions and sentences |
| `reports/` | Results |
| `packaging/` | Installer |
| `scripts/` | Helpers |
| `gui/` | The version 2 interface, kept for reference |

## Test

```powershell
python -m unittest discover -s brain/tests -t .
```

```powershell
engine\build.bat test
```

| To check | Run |
|---|---|
| Search accuracy | `python -m brain evaluate` |
| Search speed | `engine\build.bat bench` |
| Course discovery | `python scripts/intake_eval.py --root <notes> --work <empty folder> --variant natural` |
| Offline | `python packaging/offline_test.py` |
| Memory planner | `python -m brain.prove_memory` |

## Build the installer

Needs PyInstaller and Inno Setup 6.

```powershell
python packaging/build_app.py
```

Makes `dist/Madad_Setup_v3.exe`. Add `--app` for the folder only. It is 1.2 GB, above GitHub's 100 MB limit, so it is never committed.

## Rules

1. **From scratch means from scratch.** No library for the Engine's structures or the evaluation metrics.
2. **The halves stay apart.** A new field between them goes in the interface contract first.
3. **No logic in the interface.** `web/` shows what the server decides.
4. **Text is untrusted.** Put document text on the page with `textContent` only.
5. **Never fail silently.** Name the file and the reason.
6. **Never touch the student's files.**
7. **Measure before claiming,** and write down what did not work.
8. **Plain words** on the screen: say what happens, then what to do.

## Common changes

| To add | Change |
|---|---|
| A file type | A function in `parsers.py`, registered in `PARSERS` |
| A computed question | A generator in `problems.py`, with an independent check in its tests |
| A semester style | `terms.py`, with a case in `test_semesters.py` |
| A notebook action | `notebook.py`, then one line in `extras.py` |
| A command in `Ctrl K` | The `acts` list in `web/room.js` |
