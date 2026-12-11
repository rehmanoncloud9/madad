"""Real slides: a PowerPoint or Word file as a PDF the desk can show.

Uses the student's own Microsoft Office, if it is installed, on a COPY of the
file with macros disabled. Without Office the desk shows the text as before.
"""

from __future__ import annotations

import hashlib
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time

KINDS = {".pptx": "PowerPoint", ".ppt": "PowerPoint", ".ppsx": "PowerPoint",
         ".docx": "Word", ".doc": "Word"}
SECONDS = 90
POWERSHELL = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32",
                          "WindowsPowerShell", "v1.0", "powershell.exe")

# The paths arrive as parameters, never as code.
_PS = r"""
param([string]$Src,[string]$Out,[string]$App,[string]$Mine)
$ErrorActionPreference='Stop'
$exe=@{PowerPoint='POWERPNT';Word='WINWORD'}[$App]
$had=@(Get-Process $exe -ErrorAction SilentlyContinue | ForEach-Object Id)
$a=New-Object -ComObject "$App.Application"
# An Office program that was not there before is ours, and ours to close.
Get-Process $exe -ErrorAction SilentlyContinue | Where-Object { $had -notcontains $_.Id } | ForEach-Object { Add-Content -Path $Mine -Value $_.Id }
$safe=$a.AutomationSecurity; $a.AutomationSecurity=3
if($App -eq 'PowerPoint'){
  $p=$a.Presentations.Open($Src,-1,0,0)
  try{ $p.SaveAs($Out,32) } finally { $p.Close(); $a.AutomationSecurity=$safe; if((Test-Path $Mine) -and $a.Presentations.Count -eq 0){ $a.Quit() } }
} else {
  $a.Visible=$false; $a.DisplayAlerts=0
  $d=$a.Documents.Open($Src,$false,$true,$false)
  try{ $d.ExportAsFixedFormat($Out,17) } finally { $d.Close([ref]0); $a.Quit([ref]0) }
}
[void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($a)
"""


def installed(app: str) -> bool:
    if sys.platform != "win32":
        return False
    import winreg
    try:
        winreg.CloseKey(winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, app + ".Application\\CLSID"))
        return True
    except OSError:
        return False


class Slides:
    def __init__(self, data_dir: str):
        self.dir = os.path.join(data_dir, "pages")
        self.state: dict = {}
        self._queue: queue.LifoQueue = queue.LifoQueue()   # the newest request is on screen
        self._lock = threading.Lock()
        self._worker = None
        self._can: dict = {}

    def can(self, path: str | None) -> bool:
        app = KINDS.get(os.path.splitext(path or "")[1].lower())
        if not app:
            return False
        if app not in self._can:
            self._can[app] = installed(app)
        return self._can[app]

    def _target(self, path: str) -> str:
        st = os.stat(path)
        key = hashlib.sha1(f"{os.path.normcase(path)}|{st.st_size}|{st.st_mtime_ns}".encode())
        return os.path.join(self.dir, key.hexdigest()[:20] + ".pdf")

    def get(self, path: str) -> tuple:
        """("ready", pdf), ("working", None) or ("failed", None)."""
        out = self._target(path)
        if os.path.exists(out):
            return "ready", out
        if self.state.get(out) == "failed":
            return "failed", None
        with self._lock:
            if out not in self.state:
                self.state[out] = "working"
                self._queue.put((path, out))
                if self._worker is None:
                    self._worker = threading.Thread(target=self._run, daemon=True)
                    self._worker.start()
        return "working", None

    def _run(self):
        while True:
            path, out = self._queue.get()
            try:
                self._convert(path, out)
                self.state[out] = "ready"
            except Exception as e:  # noqa: BLE001 - the desk falls back to text
                print(f"[slides] {os.path.basename(path)}: {e}")
                self.state[out] = "failed"

    def _convert(self, path: str, out: str) -> None:
        os.makedirs(self.dir, exist_ok=True)
        ext = os.path.splitext(path)[1].lower()
        with tempfile.TemporaryDirectory(prefix="madad_slides_", ignore_cleanup_errors=True) as tmp:
            src, made, ps, mine = (os.path.join(tmp, n)
                                   for n in ("in" + ext, "out.pdf", "go.ps1", "mine.txt"))
            shutil.copyfile(path, src)
            with open(ps, "w", encoding="utf-8-sig") as f:
                f.write(_PS)
            quiet = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                r = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                                    "-File", ps, "-Src", src, "-Out", made, "-App", KINDS[ext],
                                    "-Mine", mine], capture_output=True, timeout=SECONDS,
                                   stdin=subprocess.DEVNULL, creationflags=quiet)
            finally:
                self._close(mine, quiet)
            if not os.path.exists(made):
                raise RuntimeError((r.stderr or b"").decode("utf-8", "replace").strip()[:300]
                                   or "no PDF was made")
            shutil.copyfile(made, out + ".tmp")
            os.replace(out + ".tmp", out)

    @staticmethod
    def _close(mine: str, quiet: int) -> None:
        """Nothing Madad opened stays open, and nothing else is touched."""
        try:
            with open(mine, encoding="utf-8-sig") as f:
                ours = [x.strip() for x in f if x.strip().isdigit()]
        except (OSError, UnicodeDecodeError):
            return
        time.sleep(2)                       # a program that is closing by itself
        # The student may have opened a file of their own in the same program
        # meanwhile, and that shows a window: one with a window is left alone.
        look = ("$p = Get-Process -Id {0} -ErrorAction SilentlyContinue; if ($p -and -not "
                "$p.MainWindowTitle -and $p.ProcessName -match '^(POWERPNT|WINWORD)$') {{ $p.Kill() }}")
        for pid in ours:
            subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", look.format(pid)],
                           capture_output=True, creationflags=quiet, stdin=subprocess.DEVNULL)
