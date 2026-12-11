"""The notebook: everything the student has made, in one place, theirs to keep.

Notes, highlights, saved answers and deadlines, plus the revision sheet, the
overview, files to read, and a backup. All of it is read from or written to
data/personal; nothing here computes a score of its own.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import time
import zipfile
from collections import Counter

from . import galaxy, ics, memory, path

BACKUP_MOST = 60 * 1024 * 1024
ARRANGED = ("course_names.json", "hidden_courses.json", "semesters.json", "left_out.json")
# A line of code or a broken heading is no use on a revision sheet.
_SENTENCE = re.compile(r"^[A-Z][^=<>{}|]{30,}[.!?]$")
READABLE = {".pdf", ".pptx", ".ppt", ".ppsx", ".docx", ".doc", ".txt", ".md", ".xlsx", ".odt", ".odp", ".rtf"}


class Notebook:
    def __init__(self, studio):
        self.s = studio

    @property
    def d(self) -> dict:
        return self.s.desk.data

    def _save(self):
        self.s.desk._save()

    def _topics(self) -> dict:
        return {memory.key_of(k): k for k in self.s.meta["constellations"]}

    # -- everything the student wrote ----------------------------------------
    def everything(self, course: str = "") -> dict:
        topics, want = self._topics(), lambda c: not course or c == course
        notes = []
        for key, text in self.d["notes"].items():
            k = topics.get(key)
            # A topic can disappear when courses are rebuilt; the note must not.
            c = k["course"] if k else ""
            if want(c):
                notes.append({"key": key, "topic": k["id"] if k else None, "text": text,
                              "name": k["name"] if k else "An older topic",
                              "course_name": self.s.course_name(c) if c else ""})
        marks = []
        for m in self.d["marks"]:
            star = self.s.index.get((m["course"], m["chunk"]))
            if not want(m["course"]):
                continue
            c = self.s.desk._chunk(star)[1] if star is not None else None
            marks.append({"quote": m["quote"], "star": -1 if star is None else star, "t": m["t"],
                          "course": m["course"], "chunk": m["chunk"],
                          "course_name": self.s.course_name(m["course"]),
                          "file": path.name_of(c.source_file) if c else "",
                          "where": c.page_or_slide if c else ""})
        answers = [{**a, "claims": [{**c, "star": self.star_of(c["course"], c["chunk"])} if c.get("chunk") else c
                                    for c in a["claims"]]} for a in self.d["answers"] if want(a["course"])]
        return {"notes": notes, "marks": marks[::-1], "answers": answers[::-1]}

    def write(self, key: str, text: str) -> dict:
        with self.s.desk._lock:
            if text.strip():
                self.d["notes"][key[:200]] = text[:40000]
            else:
                self.d["notes"].pop(key, None)
            self._save()
        return {"ok": True}

    def unmark(self, course: str, chunk: str, quote: str) -> dict:
        with self.s.desk._lock:
            self.d["marks"][:] = [m for m in self.d["marks"] if (m["course"], m["chunk"], m["quote"])
                                  != (course, chunk, quote)]
            self._save()
        return {"ok": True}

    def keep_answer(self, q: str, claims: list) -> dict:
        rows, course = [], ""
        for c in claims[:12]:
            star = int(c.get("star", -1))
            row = {"text": str(c.get("text", ""))[:900], "star": star, "file": "", "where": ""}
            if star >= 0:
                course, ch = self.s.desk._chunk(star)
                # Star numbers change when courses are rebuilt; the passage id does not.
                row.update(file=path.name_of(ch.source_file), where=ch.page_or_slide,
                           course=course, chunk=ch.chunk_id)
            rows.append(row)
        if not rows or not q.strip():
            raise KeyError("There is no answer to keep.")
        with self.s.desk._lock:
            self.d["answers"].append({"id": f"a{time.time_ns()}", "q": q.strip()[:400], "course": course,
                                      "claims": rows, "t": round(time.time())})
            self._save()
        return {"ok": True}

    def drop_answer(self, aid: str) -> dict:
        with self.s.desk._lock:
            self.d["answers"][:] = [a for a in self.d["answers"] if a["id"] != aid]
            self._save()
        return {"ok": True}

    def star_of(self, course: str, chunk: str) -> int:
        return self.s.index.get((course, chunk), -1)

    # -- deadlines -----------------------------------------------------------
    def deadlines(self, now: float | None = None) -> list:
        from .desk import days_until
        now = now or time.time()
        out = [{**x, "days": days_until(x["date"], now), "course_name":
                self.s.course_name(x["course"]) if x["course"] else ""} for x in self.d["deadlines"]]
        for c, date in self.d["exams"].items():
            if c in self.s.chunks:
                out.append({"id": "", "title": "Exam", "date": date, "course": c, "done": False,
                            "course_name": self.s.course_name(c), "days": days_until(date, now)})
        return sorted((x for x in out if x["days"] >= -14), key=lambda x: (x["done"], x["date"]))

    def add_deadline(self, title: str, date: str, course: str = "") -> list:
        try:
            time.mktime(time.strptime(date, "%Y-%m-%d"))
        except (ValueError, OverflowError):
            raise KeyError("Choose a date.") from None
        if not title.strip():
            raise KeyError("Say what is due.")
        with self.s.desk._lock:
            self.d["deadlines"].append({"id": f"d{time.time_ns()}", "title": title.strip()[:120],
                                        "date": date, "course": course if course in self.s.chunks else "",
                                        "done": False})
            self._save()
        return self.deadlines()

    def change_deadline(self, did: str, done: bool | None = None, remove: bool = False) -> list:
        with self.s.desk._lock:
            for x in list(self.d["deadlines"]):
                if x["id"] == did:
                    if remove:
                        self.d["deadlines"].remove(x)
                    else:
                        x["done"] = bool(done)
            self._save()
        return self.deadlines()

    def calendar(self) -> str:
        return ics.build_calendar([{"date": x["date"], "title": " ".join(
            t for t in (x["course_name"], x["title"]) if t)} for x in self.deadlines() if not x["done"]])

    # -- files to read -------------------------------------------------------
    def files(self, course: str = "") -> list:
        out = []
        for c in self.s.meta["courses"]:
            if course and c["id"] != course:
                continue
            rows: dict = {}
            read = set(self.d["read"].get(c["id"], []))
            for i, ch in enumerate(self.s.chunks[c["id"]]):
                r = rows.setdefault(ch.source_file, {"star": c["offset"] + i, "n": 0, "read": 0})
                r["n"] += 1
                r["read"] += ch.chunk_id in read
            order = path.order(list(rows))
            out += [{"course": c["id"], "course_name": c["name"], "name": path.name_of(f),
                     "title": path.title(f), "kind": path.kind(f, rows[f]["n"]), **rows[f]} for f in order]
        return out

    def reader(self, star: int) -> dict:
        """One file, from start to end, opened at a page."""
        desk = self.s.desk
        course, ch = desk._chunk(star)
        off = next(c["offset"] for c in self.s.meta["courses"] if c["id"] == course)
        stars = [off + i for i, c in enumerate(self.s.chunks[course]) if c.source_file == ch.source_file]
        at = stars.index(star)
        a, b = max(0, at - 10), min(len(stars), at + 40)
        pages = [desk.page(s) for s in stars[a:b]]
        topic = int(self.s.star_c[star])
        k = self.s.meta["constellations"][topic]
        return {"reader": True, "topic": topic, "stop": None, "practice": [], "quiz": [topic],
                "name": path.title(ch.source_file), "course": course,
                "course_name": self.s.course_name(course), "pages": pages, "at": at - a,
                "minutes": max(1, round(sum(len(p["text"].split()) for p in pages) / 200)),
                "every": stars, "notes": self.d["notes"].get(memory.key_of(k), "")}

    # -- revision sheet and overview -----------------------------------------
    def revise(self, course: str = "", topics: list | None = None) -> dict:
        cons = self.s.meta["constellations"]
        chosen = [cons[t] for t in topics or [] if 0 <= t < len(cons)] or sorted(
            (k for k in cons if k["course"] == course), key=lambda k: -k["size"])[:15]
        if not chosen:
            raise KeyError("Choose a course.")
        marks: dict = {}
        for m in self.d["marks"]:
            star = self.s.index.get((m["course"], m["chunk"]))
            if star is not None:
                marks.setdefault(int(self.s.star_c[star]), []).append(m["quote"])
        wrong: dict = {}
        for q in self.s.quiz.mistakes(None, 60):
            if q["kind"] != "computed" and q.get("evidence"):
                wrong.setdefault(q["topic"], []).append(q["evidence"])
        out = []
        for k in chosen:
            words = [{"term": e["term"], "text": e["text"]} for e in self.s.quiz.glossary(k["course"]).entries
                     if self.s.quiz.topic_of(k["course"], e["chunk"]) == k["id"]][:6]
            said = {w["term"].lower() for w in words}
            ideas = [{"term": i["term"], "text": i["text"], "star": i["star"],
                      "where": f"{i['file']}, {i['where']}"}
                     for i in self.s.desk.ideas(k["id"]) if i["term"].lower() not in said and _SENTENCE.match(i["text"])][:4]
            out.append({"topic": k["id"], "name": k["name"], "course_name": self.s.course_name(k["course"]),
                        "words": words, "ideas": ideas, "marks": marks.get(k["id"], [])[:8],
                        "note": self.d["notes"].get(memory.key_of(k), ""),
                        "wrong": list(dict.fromkeys(wrong.get(k["id"], [])))[:4]})
        return {"topics": out}

    def overview(self) -> dict:
        q = self.s.quiz.progress()
        mem = {m["id"]: m for m in self.s.memory(False)}
        topics, cons = self._topics(), self.s.meta["constellations"]
        spent: Counter = Counter()
        for x in self.d["sessions"]:
            if x["topic"] in topics:
                spent[topics[x["topic"]]["course"]] += x["minutes"]
        by: dict = {}
        for t in q["topics"]:
            by.setdefault(t["course"], []).append(t)
        rows = []
        for c in self.s.meta["courses"]:
            mine = [k for k in cons if k["course"] == c["id"]]
            begun = [k for k in mine if mem[k["id"]]["reps"]]
            asked = sum(t["asked"] for t in by.get(c["id"], []))
            rows.append({"id": c["id"], "name": c["name"], "topics": len(mine), "begun": len(begun),
                         "recall": round(sum(memory.recall(mem[k["id"]]) for k in begun) / len(begun), 3)
                         if begun else None,
                         "asked": asked, "right": sum(t["right"] for t in by.get(c["id"], [])),
                         "minutes": round(spent[c["id"]])})
        weak = [{"topic": t["id"], "name": t["name"], "course_name": self.s.course_name(t["course"]),
                 "why": f"{round(t['recent'] * 100)}% of recent questions right"}
                for t in sorted((t for t in q["topics"] if t["recent"] is not None and t["recent"] < 0.7),
                                key=lambda t: t["recent"])][:6]
        return {"courses": rows, "weak": weak, "streak": q["streak"], "asked": q["asked"],
                "right": q["right"], "minutes": round(sum(x["minutes"] for x in self.d["sessions"])),
                "cards": self.s.deck.counts()}

    # -- taking it with you --------------------------------------------------
    def markdown(self, course: str = "") -> str:
        e, out = self.everything(course), ["# My notebook", ""]
        for n in e["notes"]:
            out += [f"## {n['name']}", "", n["text"], ""]
        if e["marks"]:
            out += ["## Highlights", ""] + [f"> {m['quote']}\n>\n> {m['file']}, {m['where']}\n" for m in e["marks"]]
        if e["answers"]:
            out += ["## Saved answers", ""]
            for a in e["answers"]:
                out += [f"### {a['q']}", ""] + [f"- {c['text']}" + (f" ({c['file']}, {c['where']})" if c["file"] else "")
                                                for c in a["claims"]] + [""]
        return "\n".join(out)

    def word(self, course: str = "") -> bytes:
        from docx import Document
        clean = lambda t: "".join(ch for ch in t if ch in "\n\t" or ord(ch) >= 32)
        e, doc = self.everything(course), Document()
        doc.add_heading("My notebook", 0)
        for n in e["notes"]:
            doc.add_heading(clean(n["name"]), 1)
            doc.add_paragraph(clean(n["text"]))
        if e["marks"]:
            doc.add_heading("Highlights", 1)
            for m in e["marks"]:
                doc.add_paragraph(clean(m["quote"]))
                doc.add_paragraph(clean(f"{m['file']}, {m['where']}")).runs[0].italic = True
        if e["answers"]:
            doc.add_heading("Saved answers", 1)
            for a in e["answers"]:
                doc.add_heading(clean(a["q"]), 2)
                for c in a["claims"]:
                    doc.add_paragraph(clean(c["text"] + (f" ({c['file']}, {c['where']})" if c["file"] else "")),
                                      style="List Bullet")
        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()

    def backup(self) -> bytes:
        """All the student's own work, and how they arranged their courses."""
        buf, root = io.BytesIO(), os.path.join(self.s.data_dir, "personal")
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
                if name.endswith((".json", ".jsonl")):
                    z.write(os.path.join(root, name), "personal/" + name)
            for name in ARRANGED:
                if os.path.exists(os.path.join(self.s.data_dir, name)):
                    z.write(os.path.join(self.s.data_dir, name), "library/" + name)
            z.writestr("library/topics.json", json.dumps(galaxy.export_topics(self.s.data_dir)))
        return buf.getvalue()

    def restore(self, blob: bytes) -> dict:
        """Put a backup back. What was there is kept in its own folder first."""
        files, arranged = {}, {}
        try:
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                if sum(i.file_size for i in z.infolist()) > BACKUP_MOST:
                    raise KeyError("That file is too big to be a Madad backup.")
                for i in z.infolist():
                    folder, _, name = i.filename.partition("/")
                    if folder == "library" and name in (*ARRANGED, "topics.json"):
                        arranged[name] = json.loads(z.read(i))
                        if not isinstance(arranged[name], (dict, list)):
                            raise ValueError
                        continue
                    if folder != "personal" or not name.endswith((".json", ".jsonl")) \
                            or os.path.basename(name) != name or ":" in name or "\\" in name:
                        raise KeyError("That is not a Madad backup.")
                    files[name] = z.read(i)
                    if name.endswith(".json") and not isinstance(json.loads(files[name]), (dict, list)):
                        raise ValueError
            if "desk.json" in files and not isinstance(json.loads(files["desk.json"]), dict):
                raise ValueError
        except (zipfile.BadZipFile, ValueError, RuntimeError, NotImplementedError):
            raise KeyError("That is not a Madad backup, or it is damaged.") from None
        if not files and not arranged:
            raise KeyError("That backup is empty.")
        topics = galaxy.checked_topics(arranged.pop("topics.json", None))
        for name, value in arranged.items():
            kind = list if name in ("hidden_courses.json",) else dict
            if not isinstance(value, kind) or not all(isinstance(x, str) for x in (
                    value if kind is list else [*value, *value.values()])):
                raise KeyError("That is not a Madad backup, or it is damaged.")
        root = os.path.join(self.s.data_dir, "personal")
        with self.s.desk._lock:
            if os.path.isdir(root):
                shutil.copytree(root, f"{root}-before-{time.time_ns()}")
            os.makedirs(root, exist_ok=True)
            for name, data in files.items():
                with open(os.path.join(root, name + ".tmp"), "wb") as f:
                    f.write(data)
                os.replace(os.path.join(root, name + ".tmp"), os.path.join(root, name))
        from .shelf import load, registry, save
        for name, value in arranged.items():
            now = load(self.s.data_dir, name, [] if isinstance(value, list) else {})
            if name == "hidden_courses.json":            # never hide everything
                value = sorted(set(value) & set(registry(self.s.data_dir)))
                if set(registry(self.s.data_dir)) - galaxy.SKIP_COURSES <= set(value):
                    continue
            save(self.s.data_dir, name, value if isinstance(value, list) else {**now, **value})
        if topics:
            galaxy.import_topics(self.s.data_dir, topics)
        self.s.reload()
        return {"ok": True, "files": len(files)}
