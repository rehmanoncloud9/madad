"""Past papers: find the questions in a paper and the page that answers each.

Madad does not mark answers. The student does, after seeing the page.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from collections import Counter

from . import path

KEEP = 30
MOST = 40
NEAR = 0.35                        # a page less alike than this is not offered
_WORD_HEAD = re.compile(r"^\W{0,3}(?:Q(?:uestion)?|Task|Problem|Exercise)\s*[.:#-]?\s*(\d{1,2})\b[\s.:)\-]*", re.I)
_NUM_HEAD = re.compile(r"^\W{0,2}(\d{1,2})\s*[.)]\s+(?=\S)")
_MARKS = re.compile(r"[\[(]?\s*(\d{1,3})\s*(?:marks?|pts?|points?)\b\s*[\])]?", re.I)
_ORDERS = re.compile(r"^(?:explain|define|find|calculate|compute|write|prove|show|state|discuss|compare|draw|"
                     r"determine|evaluate|describe|list|solve|derive|differentiate|integrate|construct|"
                     r"implement|convert|simplify|identify|give|what|why|how|which|when)\b", re.I)


def _by_heads(lines: list, rx) -> list:
    out, n = [], 0
    for line in lines:
        m = rx.match(line)
        # Numbers must count up, or it is a list inside a question.
        if m and (int(m[1]) == n + 1 or not out and int(m[1]) <= 2 or rx is _WORD_HEAD and int(m[1]) > n):
            n = int(m[1])
            out.append([line[m.end():].strip()])
        elif out:
            out[-1].append(line)
    return ["\n".join(x for x in q if x).strip() for q in out]


def questions(text: str) -> list:
    """[{"text", "marks"}] in the paper's order."""
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    found = _by_heads(lines, _WORD_HEAD)
    if len(found) < 2:
        found = max(found, _by_heads(lines, _NUM_HEAD), key=len)
    if len(found) < 2:
        parts = [p.strip() for p in re.split(r"(?<=[.?!])\s+|\n", text)]
        found = [p for p in parts if len(p.split()) >= 4 and (p.endswith("?") or _ORDERS.match(p))]
    out = []
    for q in found:
        if len(q.split()) < 3:
            continue
        m = _MARKS.search(q)
        out.append({"text": q[:1500], "marks": int(m[1]) if m and 0 < int(m[1]) <= 100 else 1})
    return out[:MOST]


class Papers:
    def __init__(self, studio):
        self.s = studio

    @property
    def _all(self) -> list:
        return self.s.desk.data["papers"]

    def choices(self) -> list:
        """Files that look like papers, by course."""
        out = []
        for cid, chunks in self.s.chunks.items():
            n = Counter(c.source_file for c in chunks)
            off = next(c["offset"] for c in self.s.meta["courses"] if c["id"] == cid)
            seen = set()
            for i, c in enumerate(chunks):
                f = c.source_file
                if f not in seen and path.kind(f, n[f]) == "practice":
                    seen.add(f)
                    name = path.title(f)
                    # A solution sheet is not something to sit.
                    out.append({"course": cid, "course_name": self.s.course_name(cid), "title": name,
                                "star": off + i, "exam": bool(re.search(r"quiz|exam|mid|final|past", f, re.I)),
                                "solved": bool(re.search(r"sol", name, re.I))})
        return sorted(out, key=lambda p: (not p["exam"], p["solved"], p["course_name"], p["title"]))

    def start(self, star: int | None = None, text: str = "", course: str = "", minutes: int = 0) -> dict:
        title, own = "Pasted paper", None
        if star is not None:
            course, c = self.s.desk._chunk(star)
            own, title = c.source_file, path.title(c.source_file)
            text = "\n".join(x.text for x in self.s.chunks[course] if x.source_file == own)
        if course and course not in self.s.chunks:
            raise KeyError("no such course")
        qs = questions(text[:60000])
        if not qs:
            raise KeyError("Madad found no questions in that. Number them, like 1. and 2., and try again.")
        for q in qs:
            q.update(answer="", mark=None, hits=self._where(q["text"], course or None, own))
        now = time.time()
        p = {"id": hashlib.sha1(f"{title}{now}".encode()).hexdigest()[:10], "title": title,
             "course": course, "t": round(now), "minutes": max(0, min(int(minutes), 300)),
             "questions": qs, "finished": False}
        with self.s.desk._lock:
            self._all.insert(0, p)
            del self._all[KEEP:]
            self.s.desk._save()
        return p

    def _where(self, text: str, course: str | None, own: str | None) -> list:
        out = []
        for h in self.s.search(text[:400], course)["results"]:
            if h["file"] == (path.name_of(own) if own else "") or (h["cosine"] or 0) < NEAR \
                    or path.kind(h["file"], 10) in ("practice", "skip"):
                continue
            star = h["star"]
            out.append({x: h[x] for x in ("star", "file", "where", "topic", "course")}
                       | ({"chunk": self.s.desk._chunk(star)[1].chunk_id} if star >= 0 else {})
                       | {"text": h["text"][:320]})
            if len(out) == 2:
                break
        return out

    def get(self, pid: str) -> dict:
        for p in self._all:
            if p["id"] == pid:
                for q in p["questions"]:      # star and topic numbers shift when notes change
                    for h in q["hits"]:
                        if h.get("chunk"):
                            h["star"] = self.s.index.get((h["course"], h["chunk"]), -1)
                            if h["star"] >= 0:
                                h["topic"] = int(self.s.star_c[h["star"]])
                return p
        raise KeyError("That paper is gone.")

    def save(self, pid: str, n: int, answer: str | None = None, mark: float | None = None) -> dict:
        with self.s.desk._lock:
            q = self.get(pid)["questions"][n]
            if answer is not None:
                q["answer"] = answer[:8000]
            if mark is not None:
                if mark not in (0, 0.5, 1):
                    raise KeyError("bad mark")
                first, q["mark"] = q["mark"] is None, mark
                if first and q["hits"]:
                    k = q["hits"][0]["topic"]
                    if 0 <= k < len(self.s.meta["constellations"]):
                        self.s.review(k, {0: 1, 0.5: 2, 1: 3}[mark], False)
            self.s.desk._save()
        return {"ok": True}

    def finish(self, pid: str) -> dict:
        with self.s.desk._lock:
            p = self.get(pid)
            p["finished"] = True
            self.s.desk._save()
        files: Counter = Counter()
        weak: dict = {}
        cons = self.s.meta["constellations"]
        for q in p["questions"]:
            if not q["hits"]:
                continue
            h = q["hits"][0]
            files[h["file"]] += 1
            if q["mark"] is not None and q["mark"] < 1 and 0 <= h["topic"] < len(cons):
                weak[h["topic"]] = cons[h["topic"]]["name"]
        marked = [q for q in p["questions"] if q["mark"] is not None]
        return {"got": sum(q["mark"] * q["marks"] for q in marked),
                "of": sum(q["marks"] for q in p["questions"]), "marked": len(marked),
                "files": [{"file": f, "n": n} for f, n in files.most_common(6)],
                "weak": [{"topic": t, "name": n} for t, n in weak.items()]}

    def remove(self, pid: str) -> dict:
        with self.s.desk._lock:
            self._all.remove(self.get(pid))
            self.s.desk._save()
        return {"ok": True}

    def list(self) -> list:
        return [{"id": p["id"], "title": p["title"], "t": p["t"], "finished": p["finished"],
                 "n": len(p["questions"]),
                 "got": sum((q["mark"] or 0) * q["marks"] for q in p["questions"]),
                 "of": sum(q["marks"] for q in p["questions"])} for p in self._all]
