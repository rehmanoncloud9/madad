"""The path: a course's files as a journey from the first lecture to the last.

Evidence for the order, best first: the university's dated week folders, then
the number in a file's name, then likeness to a file already placed. A course
with only a textbook follows the book. The order is a guess; the student can
move or skip a stop.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter

import numpy as np

BOOK = 200                         # passages: this big is a book, not a lecture
BOOK_PAGES = 5                     # textbook pages offered beside a lecture
BOOK_LIKE = 0.55                   # how close a book page must be to be offered
PART = 40                          # passages in one sitting; longer lectures are split
MIN_STOPS = 3                      # fewer lectures than this: follow the topics

_MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october november december".split(), 1)}
_DATE = re.compile(r"\b(\d{1,2})\s+(" + "|".join(_MONTHS) + r")\b", re.I)
_NUMBER = [("week", re.compile(r"week[\s_.-]*0*(\d{1,2})(?!\d)", re.I)),
           ("chapter", re.compile(r"chap(?:ter)?[\s_.-]*0*(\d{1,2})(?!\d)", re.I)),
           ("lecture", re.compile(r"lec(?:ture?)?[\s_.#-]*0*(\d{1,2})(?!\d)", re.I)),
           ("lead", re.compile(r"^\W*0*(\d{1,2})(?=[a-z]?[\s._-])", re.I))]
_LECTURE = re.compile(r"lec(?:ture?)?[\s_.#-]*0*(\d{1,2})(?!\d)", re.I)
_SKIP = re.compile(r"/submissions?/|\bsubmi(?:t|ssion)\b|course outline|rubric|syllabus|\bclos?\b|"
                   r"attributes mapping|feedback|template|safety precaution|\bproject\b|lessons? plan", re.I)
_COURSE_PAPER = re.compile(r"\b[A-Z]{2,4} ?-?\d{3}\b")
_NOT_READING = (".html", ".htm", ".txt", ".xlsx", ".xls", ".csv", ".md", ".png", ".jpg", ".jpeg",
                ".bmp", ".webp", ".gif")
_PRACTICE = re.compile(r"\blab(?:\b|(?=\d))|assign|quiz|home ?work|practice|\bexams?\b|mid ?term|"
                       r"exercise|\btasks?\b|\bsol(?:ution)?s?\b|\breport\b|past paper|formula", re.I)


def name_of(path: str) -> str:
    return path.replace("\\", "/").split("/")[-1]


def title(path: str) -> str:
    """A file name as a person would say it."""
    t = os.path.splitext(name_of(path))[0]
    t = re.sub(r"\((?:\d+|CS\d*|copy)\)|\bcopy\b", " ", t, flags=re.I)
    t = re.sub(r"[_]+", " ", t).replace("amp;", "&")
    t = re.sub(r"(?<=[A-Za-z])-(?=\d)|(?<=\d)-(?=[A-Za-z])", " ", t)
    t = re.sub(r"(Lecture|Lec)[\s.]*(\d+)[\s.]{2,}(\d+)", r"\1 \2 and \3", t)
    t = " ".join(t.split()).strip(" .-_")
    return (t[0].upper() + t[1:] if t else name_of(path))[:70]


def kind(path: str, passages: int) -> str:
    """"lecture", "book", "practice", or "skip": what a file is to a student."""
    whole = path.replace("\\", "/")
    stem, ext = os.path.splitext(name_of(path))
    name = stem.replace("_", " ")
    if ext.lower() in _NOT_READING or _SKIP.search(whole):
        return "skip"
    taught = re.search(r"lec(?:t|\b)|week|chapter|slides", name, re.I)
    if _PRACTICE.search(name) and not re.match(r"lecture", name, re.I):
        return "practice"
    if passages >= BOOK or passages > 80 and re.search(r"book|edition", name, re.I):
        return "book"
    if ext.lower() in (".docx", ".doc") and _COURSE_PAPER.search(name) and not taught:
        return "skip"                  # the course handbook
    return "lecture"


def number(path: str) -> tuple | None:
    """("lecture", (12, 2)) and so on, from the file's own name."""
    name = os.path.splitext(name_of(path))[0]
    for word, rx in _NUMBER:
        m = rx.search(name)
        if not m:
            continue
        rest = name[m.end():]
        sub = re.match(r"[.-](\d)(?!\d)", rest) if word in ("lecture", "lead") else None
        lec = _LECTURE.search(rest) if word == "week" else None
        second = int(sub[1]) if sub else int(lec[1][0]) if lec else 0
        letter = re.match(r"([a-z])(?=[\s._-])", rest)
        return word, (int(m[1]), second, ord(letter[1]) - 96 if letter and word == "lead" else 0)
    return None


def day(path: str) -> int | None:
    """Day of the year of the first date in the folders, if there is one."""
    m = _DATE.search(os.path.dirname(path.replace("\\", "/")))
    return _MONTHS[m[2].lower()] * 31 + int(m[1]) if m else None


def order(files: list, like=None, dates: dict | None = None) -> list:
    """File names in teaching order. like(a, b): similarity of two files."""
    days = {f: (dates or {}).get(f, day(f)) for f in files}
    known = [d for d in days.values() if d is not None]
    # A course that runs from autumn into January: January comes after December.
    wraps = bool(known) and max(known) - min(known) > 7 * 31
    place: dict = {}
    for f in files:
        if days[f] is not None:
            place[f] = days[f] + (12 * 31 if wraps and days[f] < 6 * 31 else 0)
    nums = {f: number(f) for f in files}
    if not place:                       # no dates anywhere: the numbers are the order
        words = Counter(n[0] for n in nums.values() if n)
        best = max(words, key=lambda w: words[w]) if words else None
        for f in files:
            if nums[f] and nums[f][0] == best:
                place[f] = float(nums[f][1][0])
    anchored = dict(place)
    for f in files:
        if f in place or not nums[f]:
            continue
        same = [(nums[g][1], anchored[g]) for g in anchored if nums[g] and nums[g][0] == nums[f][0]]
        if same:
            before = [x for x in same if x[0] <= nums[f][1]]
            place[f] = max(before)[1] if before else min(same)[1] - 0.5
    rest = [f for f in files if f not in place]
    for f in rest:
        if like and place:
            near = max(place, key=lambda g: like(f, g))
            place[f] = place[near] + 0.25
        else:
            place[f] = 1e6
    zero = ("", (0, 0, 0))
    return sorted(files, key=lambda f: (place[f], (nums[f] or zero)[1], os.path.splitext(name_of(f))[0].lower()))


def same_lecture(a: str, b: str) -> bool:
    plain = lambda f: re.sub(r"[\W_]+|\(\d+\)", "", os.path.splitext(name_of(f))[0].lower())
    strip = lambda f: re.sub(r"(?:\(\d+\)|_\d)$", "", os.path.splitext(name_of(f))[0].strip())
    return plain(a) == plain(b) or plain(strip(a)) == plain(strip(b))


def gaps(files: list) -> str | None:
    """"Lecture 9", if the numbering of the lectures has a hole in it."""
    for word in ("lecture", "week", "chapter"):
        seen: set = set()
        said = [number(f)[1] for f in files if number(f) and number(f)[0] == word]
        if word != "week" and len(said) != len(set(said)):
            continue                    # numbers used twice mean nothing
        for f in files:
            n = number(f)
            if n and n[0] == word and n[1][1] == 0 or n and word == n[0] == "week":
                seen.add(n[1][0])
                # "Lecture 5 6" and "Lecture 10 and 11" hold two.
                m = re.search(word + r"[\s_.]*\d+(?:\s+and\s+|\s*&\s*|\s{1,2}|\s*,\s*|\s*-\s*)(\d{1,2})\b",
                              name_of(f), re.I)
                if m and n[1][0] < int(m[1]) <= n[1][0] + 3:
                    seen.update(range(n[1][0], int(m[1]) + 1))
        if len(seen) >= 4:
            miss = sorted(set(range(min(seen), max(seen) + 1)) - seen)
            if miss and len(miss) <= 4:
                label = word.capitalize() + ("s " if len(miss) > 1 else " ")
                return label + (", ".join(map(str, miss[:-1])) + " and " if len(miss) > 1 else "") + str(miss[-1])
    return None


def stop_id(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


def parts(stop: dict) -> list:
    """A long lecture as several sittings; the practice comes after the last."""
    n = -(-len(stop["own"]) // PART)
    if len(stop["own"]) <= PART * 1.25:
        return [stop]
    size = -(-len(stop["own"]) // n)
    return [{**stop, "id": stop["id"] + (f"-{i + 1}" if i else ""),
             "title": f"{stop['title']} ({i + 1} of {n})",
             "own": stop["own"][i * size:(i + 1) * size],
             "practice": stop["practice"] if i == n - 1 else []} for i in range(n)]


def build(course: str, chunks: list, X: np.ndarray, labels: np.ndarray,
          topics: list | None = None) -> dict:
    """{"stops": [...], "missing": str | None}; positions are into `chunks`."""
    by: dict = {}
    for i, c in enumerate(chunks):
        by.setdefault(c.source_file, []).append(i)
    kinds = {f: kind(f, len(at)) for f, at in by.items()}

    def heart(f):
        v = np.asarray(X[by[f]], np.float32).mean(axis=0)
        return v / (np.linalg.norm(v) or 1)
    hearts = {f: heart(f) for f in by}
    dates = {f: day(f) for f in by}

    def keep_one(files):
        """One copy of each, a PDF for choice because Madad can show it."""
        out: list = []
        for f in sorted(files, key=lambda f: (-len(by[f]) // 3, not f.lower().endswith(".pdf"), len(f))):
            twin = next((g for g in out if same_lecture(f, g) or abs(len(by[f]) - len(by[g])) <= 2
                         and len(by[f]) > 2 and float(hearts[f] @ hearts[g]) > 0.985), None)
            if twin is None:
                out.append(f)
            elif dates[twin] is None:   # the copy in a dated folder knows when it was taught
                dates[twin] = dates[f]
        return out
    lectures = keep_one([f for f in by if kinds[f] == "lecture"])
    practice = keep_one([f for f in by if kinds[f] == "practice"])
    books = keep_one([f for f in by if kinds[f] == "book"])
    wanted = set(topics) if topics else None
    line = order(lectures, lambda a, b: float(hearts[a] @ hearts[b]), dates)
    book = None
    if books and lectures:
        total = {b: sum(float(hearts[b] @ hearts[f]) for f in lectures) for b in books}
        book = max(total, key=lambda b: total[b])
    elif books:
        book = max(books, key=lambda b: len(by[b]))

    def from_book(v, skip=()):
        if not book:
            return []
        at = [i for i in by[book] if i not in skip
              and (wanted is None or int(labels[i]) in wanted)
              and len(chunks[i].text.split()) >= 40]
        if not at:
            return []
        s = np.asarray(X[at], np.float32) @ v
        best = [at[j] for j in np.argsort(-s)[:BOOK_PAGES] if s[j] >= BOOK_LIKE]
        return sorted(best)
    stops = []
    if len(line) >= MIN_STOPS:
        for f in line:
            at = by[f]
            if wanted is not None:
                inside = [i for i in at if int(labels[i]) in wanted]
                if len(inside) < 2 or len(inside) < 0.25 * len(at) and len(inside) < 5:
                    continue
                at = inside
            stops.append({"id": stop_id(course, f), "title": title(f), "file": f, "own": at,
                          "book": [], "practice": []})
        if stops:
            # Practice belongs with the lecture taught just before it.
            at_hand = {s["file"]: s for s in stops}
            for f in practice:
                merged = order(line + [f], lambda a, b: float(hearts[a] @ hearts[b]), dates)
                if dates[f] is not None:
                    earlier = [g for g in merged[:merged.index(f)] if g in at_hand]
                    home = earlier[-1] if earlier else None
                else:
                    home = max(at_hand, key=lambda g: float(hearts[f] @ hearts[g]))
                    if float(hearts[f] @ hearts[home]) < 0.35:
                        home = None
                if home and (wanted is None or any(int(labels[i]) in wanted for i in by[f])):
                    if len(at_hand[home]["practice"]) < 6:
                        at_hand[home]["practice"].append({"title": title(f), "at": by[f][0]})
    stops = [p for s in stops for p in parts(s)]
    for p in stops:
        v = np.asarray(X[p["own"]], np.float32).mean(axis=0)
        p["book"] = from_book(v / (np.linalg.norm(v) or 1))
    return {"stops": stops, "missing": gaps(line) if wanted is None else None, "book": book,
            "by_book": by.get(book, []) if book else []}
