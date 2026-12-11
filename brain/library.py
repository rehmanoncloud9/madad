"""The student's library: pick folders, confirm courses, index, all in the
background. One job at a time; the page polls it. Thin layer over intake."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import traceback


class Job:
    def __init__(self):
        self.state = {"kind": "", "status": "idle", "stage": "", "done": 0,
                      "total": 0, "detail": ""}
        self.result = None
        self._lock = threading.Lock()
        self.cancel = threading.Event()

    def start(self, kind: str, work) -> bool:
        with self._lock:
            if self.state["status"] == "running":
                return False
            self.cancel = threading.Event()
            self.result = None
            self.state = {"kind": kind, "status": "running", "stage": "",
                          "done": 0, "total": 0, "detail": ""}

        def progress(p=None, **kw):
            p = {**(p if isinstance(p, dict) else {}), **kw}
            self.state = {**self.state,
                          **{k: p[k] for k in ("stage", "done", "total", "detail") if k in p}}

        def run():
            try:
                self.result = work(progress, self.cancel)
                end = "cancelled" if self.cancel.is_set() else "done"
                self.state = {**self.state, "status": end}
            except Exception as e:  # noqa: BLE001 - shown to the student
                if not self.cancel.is_set():
                    traceback.print_exc()
                self.state = {**self.state, "detail": str(e),
                              "status": "cancelled" if self.cancel.is_set() else "failed"}
        threading.Thread(target=run, daemon=True).start()
        return True


def _pick(flag: str) -> str:
    """Native window, in its own process because Tk wants the main thread."""
    cmd = ([sys.executable] if getattr(sys, "frozen", False)
           else [sys.executable, "-X", "utf8", "-m", "brain.library"]) + [flag]
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return (out.stdout or "").strip()


def pick_folder() -> str:
    return _pick("--pick-folder")


def pick_files() -> list:
    return [p for p in _pick("--pick-files").splitlines() if p.strip()]


def pick_main(argv: list) -> bool:
    """Show the window this process was started for. False if it was not."""
    if "--pick-folder" not in argv and "--pick-files" not in argv:
        return False
    import tkinter
    from tkinter import filedialog
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", 1)
    if "--pick-files" in argv:
        got = filedialog.askopenfilenames(title="Choose files for Madad", filetypes=[
            ("Notes", "*.pdf *.pptx *.ppt *.ppsx *.docx *.doc *.txt *.md *.xlsx *.odt *.odp *.rtf "
                      "*.png *.jpg *.jpeg *.zip *.rar *.7z"), ("All files", "*.*")])
    else:
        got = [filedialog.askdirectory(title="Choose a folder for Madad")]
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8")
        print("\n".join(str(p) for p in got if p))
    return True


def usual_places() -> list:
    home = os.path.expanduser("~")
    roots = [home] + [os.environ[k] for k in ("OneDrive",) if os.environ.get(k)]
    found, seen = [], set()
    for root in roots:
        for name in ("Desktop", "Documents", "Downloads"):
            p = os.path.join(root, name)
            real = os.path.normcase(os.path.realpath(p))
            if os.path.isdir(p) and real not in seen:
                seen.add(real)
                found.append({"name": name if root == home else f"{name} in OneDrive",
                              "path": p})
    return found


if __name__ == "__main__":
    pick_main(sys.argv)
