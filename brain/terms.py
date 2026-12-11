"""Which semester a folder belongs to, read from how students name folders.

"Sem-3", "3rd Semester", "Third sem", "Semester III", "S3", "Semester 3 (Fall 2024)"
are one semester; "Year 2/Semester 1" is the third; "Fall 2024" and "FA24" stay
as they are, because nothing says which semester of the degree that was.
"""

from __future__ import annotations

import os
import re
import unicodedata

_WORDS = {w: i + 1 for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split())}
_WORDS.update({w: i + 1 for i, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve".split())})
_ROMAN = {r: i + 1 for i, r in enumerate("i ii iii iv v vi vii viii ix x xi xii".split())}
_YEARS = {"freshman": 1, "sophomore": 2, "junior": 3, "senior": 4, "final": 4}
_NUM = r"(\d{1,2}|" + "|".join(sorted([*_WORDS, *_ROMAN], key=len, reverse=True)) + r")(?:st|nd|rd|th)?"
_SEM = r"(?:semesters?|sem|smstr|semster|semister)"
_SEMESTER = re.compile(rf"(?:^|\s){_SEM}\s*{_NUM}(?=\s|$)(?!\s(?:to\s)?\d{{1,2}}(?:\s|$))|(?:^|\s){_NUM}\s*{_SEM}(?=\s|$)|^term\s*{_NUM}$|^{_NUM}\s*term$")
_SHORT = re.compile(r"^s(\d{1,2})$")
_SEASON = re.compile(r"(?:^|\s)(fall|autumn|spring|summer|winter|fa|sp|su)\s*(?:of\s*)?(20\d\d|\d\d)(?=\s|$)")
_SEASON2 = re.compile(r"(?:^|\s)(20\d\d)\s*(fall|autumn|spring|summer|winter)(?=\s|$)")
_YEAR = re.compile(rf"^(?:year|yr)\s*{_NUM}$|^{_NUM}\s*(?:year|yr)$|^(freshman|sophomore|junior|senior|final)\s*(?:year|yr)$")
_SESSION = re.compile(r"^(?:session\s*)?(20\d\d)\s+(?:20)?(\d\d)$")
_URDU = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
SEASONS = {"spring": 1, "summer": 2, "fall": 3, "winter": 4}


def _norm(name: str) -> str:
    n = unicodedata.normalize("NFKC", name).translate(_URDU).lower().replace("سمسٹر", "semester")
    n = re.sub(r"(?<=[a-z])(?=\d)", " ", n) if re.match(r"^\s*(sem|term|year|yr|fall|spring|summer|winter)", n) else n
    n = re.sub(r"[_\-.,;:()\[\]{}+&'’/\\]+", " ", n)
    return re.sub(r"\s+", " ", n).strip()


def _n(s: str) -> int:
    return int(s) if s.isdigit() else _WORDS.get(s) or _ROMAN.get(s) or 0


def read(name: str) -> dict:
    """{"sem": 3, "season": (2024, 3), "year": 2}: whatever the name says."""
    n, out = _norm(name), {}
    m = _SEMESTER.search(n)
    if m:
        out["sem"] = _n(next(g for g in m.groups() if g))
    elif _SHORT.match(n):
        out["sem"] = int(_SHORT.match(n).group(1))
    if not 1 <= out.get("sem", 1) <= 12:
        out.pop("sem")
    m = _SEASON.search(n)
    if m:
        y, s = int(m.group(2)), {"fa": "fall", "autumn": "fall", "sp": "spring", "su": "summer"}.get(m.group(1), m.group(1))
        out["season"] = (y if y > 100 else 2000 + y, SEASONS[s])
    elif _SEASON2.search(n):
        m = _SEASON2.search(n)
        out["season"] = (int(m.group(1)), SEASONS[{"autumn": "fall"}.get(m.group(2), m.group(2))])
    m = _YEAR.match(n)
    if m and not out:
        y = _YEARS.get(m.group(3) or "") or _n(m.group(1) or m.group(2) or "0")
        out.update({"year": y} if 1 <= y <= 6 else {})
    m = _SESSION.match(n)
    if m and not out and (int(m.group(2)) - int(m.group(1))) % 100 == 1:
        out["session"] = int(m.group(1))
    return out


def is_term(name: str) -> bool:
    """A folder that only says when: every word of it is about a semester."""
    if not read(name):
        return False
    n = _SEASON.sub(" ", _SEASON2.sub(" ", _SEMESTER.sub(" ", _norm(name))))
    rest = [w for w in n.split() if not re.fullmatch(
        r"\d{1,4}(st|nd|rd|th)?|s\d{1,2}|year|yr|st|nd|rd|th|courses?|subjects?|notes|stuff|material|study|all|my|the|of|session|"
        r"complete|done|current|old|new|final|b[se]\w{0,3}|cs|se|it|ai|ee|gpa|uni|university", w)
        and w not in _WORDS and w not in _YEARS]
    return not rest


def without(name: str) -> str:
    """"Sem3 - Calculus" is the course Calculus."""
    if is_term(name) or not {"sem", "season"} & set(read(name)):
        return name
    # Only a whole piece is taken off: the rest keeps the student's own spelling.
    bits = [b for b in re.split(r"\s+[-–—|:]\s+|_+|\s*[()\[\]]\s*", name) if b.strip()]
    left = [b for b in bits if not is_term(b)]
    return " ".join(left).strip() if left and len(left) < len(bits) else name


def label(t: dict) -> str:
    if t.get("sem"):
        return f"Semester {t['sem']}"
    if t.get("season"):
        y, s = t["season"]
        return f"{next(k for k, v in SEASONS.items() if v == s).title()} {y}"
    if t.get("year"):
        return f"Year {t['year']}"
    if t.get("session"):
        return f"{t['session']}-{(t['session'] + 1) % 100:02d}"
    return ""


def of_folders(parts) -> str:
    """The semester a chain of folders (outermost first) says, or ""."""
    got: dict = {}
    parts = list(parts)
    for above, p in zip(parts, parts[1:]):             # "Year 2 / Fall" is the third too
        if "year" in read(above) and _norm(p) in ("fall", "autumn", "spring"):
            got["sem"] = 2 if _norm(p) == "spring" else 1
    for p in parts:
        for k, v in read(p).items():
            got.setdefault(k, v)
    if got.get("year") and got.get("sem", 9) <= 2:      # "Year 2 / Semester 1" is the third
        got["sem"] += 2 * (got["year"] - 1)
    return label(got)


def of_path(path: str) -> str:
    return of_folders(os.path.dirname(path).replace("\\", "/").split("/"))


def common(said: list) -> str:
    """What most of a course's files say. A few old papers in a folder called
    Fall 2021 do not make it a Fall 2021 course."""
    top = max(set(said), key=said.count) if said else ""
    return top if said and 2 * said.count(top) > len(said) else ""


def key(term: str) -> tuple:
    """Sorts terms from the oldest to the newest; unknown ones come first."""
    t = read(term)
    if t.get("sem"):
        return (3, t["sem"], 0, "")
    if t.get("season"):
        return (2, *t["season"], "")
    if t.get("year"):
        return (2, t["year"], 0, "")
    if t.get("session"):
        return (2, t["session"], 0, "")
    return (1 if term else 0, 0, 0, term.lower())


def tidy(text: str) -> str:
    """What a student typed, written the same way every time."""
    text = " ".join(text.split())[:30]
    return label(read(text)) if is_term(text) else f"Semester {int(text)}" if re.fullmatch(r"\d{1,2}", text) else text
