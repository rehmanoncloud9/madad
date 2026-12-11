"""One command: source tree -> dist/Madad_Setup_v3.exe. Needs PyInstaller and
Inno Setup 6. Ships models and program only, never anybody's notes.

    python packaging/build_app.py            # app folder + installer
    python packaging/build_app.py --app      # app folder only
"""
import glob
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
WORK, OUT = os.path.join(ROOT, "build", "app"), os.path.join(ROOT, "dist", "Madad")
SKIP = ("torch transformers sentence_transformers sklearn scipy pandas matplotlib streamlit "
        "tensorflow pyarrow numba IPython notebook pytest sympy cv2 onnx altair boto3 "
        "jax keras nltk spacy datasets accelerate torchvision torchaudio").split()
HIDDEN = ("brain.organizer brain.judge brain.sorter brain.intake brain.quizgen "
          "brain.problems brain.onnx_graph brain.library brain.quizroom brain.desk brain.path brain.extras brain.carry brain.shelf brain.shelf_api brain.deck brain.notebook brain.papers brain.slides brain.concepts brain.cloze brain.topics brain.terms brain.study_or_not brain.legacy_office uvicorn.lifespan.on "
          "uvicorn.loops.auto uvicorn.protocols.http.auto").split()


def copy(src, *dst):
    to = os.path.join(OUT, *dst)
    os.makedirs(os.path.dirname(to), exist_ok=True)
    (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, to)


def app():
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--windowed",
           "--name", "Madad", "--distpath", os.path.dirname(OUT), "--workpath", WORK,
           "--specpath", WORK, "--paths", ROOT, "--log-level", "WARN"]
    for m in SKIP:
        cmd += ["--exclude-module", m]
    for m in HIDDEN:
        cmd += ["--hidden-import", m]
    for m in ("docx", "pptx"):
        cmd += ["--collect-data", m]
    icon = os.path.join(ROOT, "packaging", "madad.ico")
    if os.path.exists(icon):
        cmd += ["--icon", icon]
    subprocess.run(cmd + [os.path.join(ROOT, "packaging", "madad_app.py")], check=True)

    from brain.nn import find_encoder
    copy(os.path.join(ROOT, "web"), "web")
    copy(os.path.join(ROOT, "engine", "build", "madad_engine.exe"),
         "engine", "build", "madad_engine.exe")
    copy(os.path.join(ROOT, "reports", "sorter.json"), "reports", "sorter.json")
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        copy(os.path.join(find_encoder(), name), "models", "minilm", name)
    slm = os.path.join(ROOT, "data", "models", "slm")
    server = glob.glob(os.path.join(slm, "**", "llama-server.exe"), recursive=True)[0]
    here = os.path.dirname(server)
    for f in os.listdir(here):
        if f == "llama-server.exe" or f.endswith(".dll") or "LICENSE" in f.upper():
            copy(os.path.join(here, f), "models", "slm", "llama", f)
    # A clean PC may lack the Visual C++ runtime llama.cpp needs.
    for dll in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll"):
        path = os.path.join(os.environ["SystemRoot"], "System32", dll)
        if os.path.exists(path):
            copy(path, "models", "slm", "llama", dll)
    gguf = glob.glob(os.path.join(slm, "**", "*.gguf"), recursive=True)[0]
    copy(os.path.join(ROOT, "packaging", "NOTICES.txt"), "NOTICES.txt")
    copy(gguf, "models", "slm", os.path.basename(gguf))
    for bad in ("courses", "registry.json", "personal"):
        for root, dirs, files in os.walk(OUT):
            if bad in dirs or bad in files:
                raise SystemExit(f"private data in the build: {os.path.join(root, bad)}")


def installer():
    iscc = next(p for p in (
        os.path.join(os.environ["LOCALAPPDATA"], "Programs", "Inno Setup 6", "ISCC.exe"),
        r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe") if os.path.exists(p))
    subprocess.run([iscc, "/Qp", os.path.join(ROOT, "packaging", "madad_v3.iss")], check=True)


if __name__ == "__main__":
    app()
    if "--app" not in sys.argv:
        installer()
