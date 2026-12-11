"""Build data/demo/Messy Desktop: copies of course files the Sorter never saw
in training, under the sort of names real downloads have. Originals are only
read. Run after training: python scripts/make_demo_desk.py "D:\\Study Material"
"""
import json
import os
import random
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "demo", "Messy Desktop")
NAMES = ["final FINAL (3)", "Untitled", "scan_0231", "doc1", "New doc (2)",
         "download", "lec sir sent", "IMPORTANT", "asdf", "WhatsApp file 04",
         "print this", "slides latest", "temp", "READ BEFORE EXAM", "copy of copy",
         "file (7)", "untitled-2", "notes maybe", "xyz", "send to ali"]


def main(source: str) -> None:
    with open(os.path.join(ROOT, "data", "models", "sorter", "split.json"),
              encoding="utf-8") as f:
        test = json.load(f)["test"]
    on_disk = {}
    for base, dirs, files in os.walk(source):
        dirs[:] = [d for d in dirs if d != "node_modules" and not d.startswith(".")]
        for name in files:
            on_disk.setdefault(name.lower(), []).append(os.path.join(base, name))
    rng = random.Random(4)
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    picks = []
    for course, files in sorted(test.items()):
        files = sorted(files)
        rng.shuffle(files)
        got = 0
        for rel in files:
            tail = rel.replace("\\", "/").lower()
            hit = next((p for p in on_disk.get(os.path.basename(tail), [])
                        if p.replace("\\", "/").lower().endswith(tail)
                        and 2000 < os.path.getsize(p) < 6_000_000), None)
            if hit and hit.lower().endswith((".pdf", ".pptx", ".docx")):
                picks.append((course, hit))
                got += 1
            if got == 2:
                break
    rng.shuffle(picks)
    key = {}
    for i, (course, path) in enumerate(picks[:len(NAMES)]):
        name = NAMES[i] + os.path.splitext(path)[1].lower()
        shutil.copyfile(path, os.path.join(OUT, name))
        key[name] = course
    with open(os.path.join(OUT, "grocery list.txt"), "w", encoding="utf-8") as f:
        f.write("milk, eggs, bread, tea bags, onions, rice, washing powder. "
                "Call the electrician about the fan before Sunday evening.\n")
    key["grocery list.txt"] = None
    with open(os.path.join(ROOT, "data", "demo", "answers.json"), "w",
              encoding="utf-8") as f:
        json.dump(key, f, indent=1)
    print(len(key), "files in", OUT)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else r"D:\Study Material")
