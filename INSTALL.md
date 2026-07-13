# Installing Madad

Madad is an offline study-search engine — everything runs on your machine, nothing goes to the cloud. Install budget: **zip to first search in under 10 minutes.**

## Requirements

- Windows 10/11
- [Python 3.10+](https://www.python.org/downloads/) — tick **"Add python.exe to PATH"** during setup
- ~500 MB free disk (dependencies + embedding model)

## Five steps

1. **Unzip** the Madad folder anywhere (e.g. `C:\Madad`). If you received it without a prebuilt Engine, also install MinGW g++ — `install.bat` will tell you if this applies.

2. **Run `install.bat`** (double-click, or run in a terminal to watch progress). It creates a private `.venv`, installs the Python dependencies, and verifies/builds the search Engine. Safe to re-run — it resumes where it stopped.

3. **Ingest your first course.** Open a terminal in the Madad folder:

   ```
   .venv\Scripts\activate
   python -m brain ingest "D:\Study Material\Semester 2\DBS" --course DBS
   ```

   Every file is reported as parsed or failed by name. The **first ingest downloads the embedding model (~90 MB, one time)**.

4. **Search.**

   ```
   python -m brain query "how does normalization reduce redundancy" --course DBS
   ```

   Or use the graphical interface:

   ```
   streamlit run gui/app.py
   ```

5. **(Optional) OCR for images:** install [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) (~60 MB) to ingest photographed slides/notes. Without it, image files are reported by name and skipped — nothing else is affected.

## Uninstall

Delete the folder. That's all — the only things outside it are pip's cache and the embedding model cache (`%USERPROFILE%\.cache`), both safe to leave or delete.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Python not found` | Reinstall Python with "Add to PATH" ticked, reopen the terminal |
| `engine\build\madad_engine.exe is missing` | Copy the prebuilt exe into `engine\build\`, or install MinGW g++ and re-run `install.bat` |
| First search is slow | One-time model download/load; subsequent searches are milliseconds |
| Image files listed as failed | Install Tesseract (step 5) and re-ingest the course |

<!-- TODO before beta: add screenshots for steps 2-4 (install run, first ingest report, first search + GUI). -->
