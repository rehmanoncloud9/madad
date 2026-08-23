"""`brain doctor` — one-command health check of the whole installation.

Checks are read-only and fail-soft per item: every problem is reported with
its fix, the exit code is 1 only when something REQUIRED is broken. This is
the first thing to run when anything feels wrong (and after installs).
"""

from __future__ import annotations

import os


class DoctorReport:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, name: str, ok: bool, detail: str = "",
            required: bool = True) -> None:
        self.items.append({"name": name, "ok": bool(ok),
                           "detail": detail, "required": required})

    @property
    def healthy(self) -> bool:
        return all(i["ok"] for i in self.items if i["required"])

    def format(self) -> str:
        lines = []
        for i in self.items:
            mark = "OK  " if i["ok"] else ("MISS" if i["required"] else "optn")
            lines.append(f"[{mark}] {i['name']}" +
                         (f" — {i['detail']}" if i["detail"] else ""))
        lines.append("")
        lines.append("doctor: all good." if self.healthy
                     else "doctor: problems found — fix the MISS rows above.")
        return "\n".join(lines)


def run_doctor(data_dir: str = "data",
               engine_path: str = "engine/build/madad_engine.exe",
               deep: bool = False) -> DoctorReport:
    report = DoctorReport()

    # Engine binary present?
    engine_abs = os.path.abspath(engine_path)
    if os.path.exists(engine_abs):
        report.add("engine binary", True, engine_abs)
    else:
        report.add("engine binary", False,
                   f"{engine_abs} not found — run engine\\build.bat")

    # Registry + per-course files.
    registry_path = os.path.join(data_dir, "registry.json")
    try:
        from .interface_files import InterfaceFileError, read_registry
        entries = read_registry(registry_path)
        report.add("registry", True, f"{len(entries)} course(s)")
        for cid, entry in sorted(entries.items()):
            missing = [name for name, rel in entry.get("index_paths", {}).items()
                       if not os.path.exists(os.path.join(data_dir, rel))]
            if missing:
                report.add(f"course {cid}", False,
                           f"missing index files: {', '.join(missing)}")
            else:
                report.add(f"course {cid}", True,
                           f"{entry.get('chunk_count', '?')} chunks")
    except Exception as e:  # noqa: BLE001 - doctor reports, never crashes
        report.add("registry", False, str(e))

    # Embedding cache writable?
    cache_dir = os.path.join(data_dir, "cache", "embeddings")
    try:
        os.makedirs(cache_dir, exist_ok=True)
        probe = os.path.join(cache_dir, ".probe")
        with open(probe, "w") as f:
            f.write("x")
        os.remove(probe)
        report.add("embedding cache", True, cache_dir)
    except OSError as e:
        report.add("embedding cache", False, str(e), required=False)

    # Optional ML stack. `find_spec` checks INSTALLED without EXECUTING the
    # import — importing torch/tensorflow can take minutes and can raise
    # OSError on half-broken installs (WinError 1114). `deep=True` pays the
    # full import cost and reports what actually happens.
    if deep:
        try:
            import sentence_transformers  # noqa: F401
            report.add("sentence-transformers", True, "imports cleanly")
        except Exception:  # noqa: BLE001 - doctor reports, never crashes
            report.add("sentence-transformers", False,
                       "import failed — semantic/hybrid need a working "
                       "install (pip install -r requirements.txt)",
                       required=False)
    else:
        import importlib.util
        spec = importlib.util.find_spec("sentence_transformers")
        if spec is not None:
            report.add("sentence-transformers", True,
                       "installed (use --deep to verify the import)")
        else:
            report.add("sentence-transformers", False,
                       "not installed — semantic/hybrid need it "
                       "(pip install -r requirements.txt)", required=False)

    # Trained models present?
    models_root = os.path.join("data", "models")
    model_dirs = ([d for d in os.listdir(models_root)
                   if os.path.isdir(os.path.join(models_root, d))]
                  if os.path.isdir(models_root) else [])
    if model_dirs:
        report.add("trained classifiers", True,
                   ", ".join(sorted(model_dirs)))
    else:
        report.add("trained classifiers", False,
                   "none yet — tagging runs after `brain train --courses ...`",
                   required=False)

    # Ollama reachable? (optional layer)
    try:
        import urllib.request
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        report.add("ollama (ask mode)", True, "reachable")
    except Exception:  # noqa: BLE001
        report.add("ollama (ask mode)", False,
                   "not running — ask mode unavailable (everything else works)",
                   required=False)

    # Personal-store pulse (informational): streak + artifact sizes.
    try:
        from .util import current_streak, read_activity

        streak = current_streak(data_dir=data_dir)
        entries = read_activity(data_dir)
        report.add("activity log", True,
                   f"{len(entries)} entr(y/ies), streak {streak} day(s)",
                   required=False)
    except Exception:  # noqa: BLE001
        report.add("activity log", False, "unreadable", required=False)

    cache_bytes = 0
    if os.path.isdir(cache_dir):
        for name in os.listdir(cache_dir):
            p = os.path.join(cache_dir, name)
            if os.path.isfile(p):
                try:
                    cache_bytes += os.path.getsize(p)
                except OSError:
                    pass
    report.add("embedding cache size", True,
               f"{cache_bytes / (1024 * 1024):.1f} MiB", required=False)

    return report
