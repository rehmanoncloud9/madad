"""The student's courses and the files in them.

Each course has a list of its files (intake_manifest/<id>.json). This module
compares that list with a folder, decides what is new, and says what a change
(add, replace, remove, move, join, delete) would make the list. intake.build
does the indexing. Nothing here ever touches the student's own files.

A file is known by its contents. Moved or renamed on disk, it is the same file;
edited in the same place, it is a new version of it.
"""

from __future__ import annotations

import json
import os
import re
import shutil

import numpy as np

from . import galaxy, path, terms
from .interface_files import read_chunk_file, read_registry, write_json_family

NOTE = "left_out.json"          # {sha: name} of files the student took out
SEEN = "intake_seen.json"       # paths a finished build has already dealt with
TERMS = "semesters.json"        # {course: the semester the student, or the scan, gave it}
NOW = "semester_now.json"       # the semester being studied, when the student has said


def load(data_dir: str, name: str, default):
    try:
        with open(os.path.join(data_dir, name), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save(data_dir: str, name: str, value) -> None:
    p = os.path.join(data_dir, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=1)
    os.replace(p + ".tmp", p)


def registry(data_dir: str) -> dict:
    return read_registry(os.path.join(data_dir, "registry.json"))


def _same_path(p: str) -> str:
    return os.path.normcase(os.path.abspath(p)) if p else ""


def manifest(data_dir: str, cid: str) -> dict | None:
    """A course's files. One indexed before file lists were kept is rebuilt from
    its folder, so adding to it can never replace what is there."""
    m = load(data_dir, os.path.join("intake_manifest", cid + ".json"), None)
    if m is not None:
        return m
    entry = registry(data_dir).get(cid)
    root = load(data_dir, "note_folders.json", {}).get(cid)
    if not entry or not root:
        return None
    from .intake import _sha256
    files = {}
    for c in read_chunk_file(os.path.join(data_dir, entry["index_paths"]["chunks"])):
        files.setdefault(c.source_file, c.doc_type)
    rows = []
    for rel, kind in files.items():
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            return None                       # cannot be listed in full
        rows.append({"sha256": _sha256(p), "rel": rel, "doc_type": kind, "path": p})
    return {"id": cid, "name": load(data_dir, "course_names.json", {}).get(cid, cid), "files": rows}


def manifests(data_dir: str) -> dict:
    out = {}
    for cid in registry(data_dir):
        if cid not in galaxy.SKIP_COURSES:
            m = load(data_dir, os.path.join("intake_manifest", cid + ".json"), None)
            if m:
                out[cid] = m
    return out


def merge(old: list, new: list) -> tuple:
    """(files, {"added", "changed"}) after `new` files join a course's `old`
    ones. Names already in use are kept, so passage ids do not change."""
    rows = {m["sha256"]: dict(m) for m in old}
    at = {_same_path(m.get("path")): m["sha256"] for m in rows.values() if m.get("path")}
    said: dict = {"added": [], "changed": []}
    for f in new:
        sha, place = f.get("sha256"), _same_path(f.get("path"))
        if not sha:
            continue
        before = at.get(place)
        if sha in rows:
            m = rows[sha]
            if not os.path.isfile(m.get("path") or ""):
                m["path"] = f.get("path", "")          # moved or renamed on disk
            if before and before != sha:               # it now equals another file
                said["changed"].append(rows.pop(before)["rel"])
        elif before in rows:                           # a new version of the same file
            m = rows.pop(before)
            rows[sha] = {**m, "sha256": sha, "path": f.get("path", "")}
            said["changed"].append(m["rel"])
        else:
            rel = f["rel"].replace("\\", "/")
            taken = {m["rel"].lower() for m in rows.values()}
            stem, ext = os.path.splitext(rel)
            n = 1
            while rel.lower() in taken:
                n += 1
                rel = f"{stem} [{n}]{ext}"
            rows[sha] = {"sha256": sha, "rel": rel, "doc_type": f.get("doc_type", "lecture"),
                         "path": f.get("path", "")}
            said["added"].append(rel)
        if place:
            at[place] = sha
    return list(rows.values()), said


def drop(data_dir: str, cid: str) -> None:
    """Take a course out of Madad's index. The files on disk stay."""
    reg = registry(data_dir)
    reg.pop(cid, None)
    write_json_family(os.path.join(data_dir, "registry.json"),
                      json.dumps({"courses": reg}, ensure_ascii=False, indent=2).encode("utf-8"), "registry")
    shutil.rmtree(os.path.join(data_dir, "courses", cid), ignore_errors=True)
    for p in (os.path.join("intake_manifest", cid + ".json"),
              *(os.path.join("quizbank", f"{cid}.{x}.json") for x in ("cloze", "glossary", "topics"))):
        try:
            os.remove(os.path.join(data_dir, p))
        except OSError:
            pass
    for name in ("course_names.json", TERMS, "note_folders.json"):
        d = load(data_dir, name, {})
        if d.pop(cid, None) is not None:
            save(data_dir, name, d)
    hidden = load(data_dir, "hidden_courses.json", [])
    if cid in hidden:
        save(data_dir, "hidden_courses.json", [x for x in hidden if x != cid])


# -- what a scan found ---------------------------------------------------------

def _is_inside(p: str, folder: str) -> bool:
    return bool(folder) and (_same_path(p) + os.sep).startswith(_same_path(folder) + os.sep)


def _roots(data_dir: str, man: dict) -> dict:
    """{course: the folder that holds it}, only where that says something."""
    out = {}
    for cid, m in man.items():
        real = [f["path"] for f in m["files"] if f.get("path") and not _is_inside(f["path"], data_dir)]
        if not real:
            continue
        try:
            root = os.path.commonpath([os.path.dirname(os.path.abspath(p)) for p in real])
        except ValueError:
            continue
        # A folder directly under a drive, or the home folder, says nothing.
        if len(root.strip(os.sep).split(os.sep)) > 2 \
                and os.path.normcase(root) != os.path.normcase(os.path.expanduser("~")):
            out[cid] = root
    return out


def plan(data_dir: str, found: dict, embedder=None) -> dict:
    """Mark every file of a scan as known, changed, taken out or new, and say
    which course each group most likely belongs to. Changes `found` in place."""
    man, out = manifests(data_dir), load(data_dir, NOTE, {})
    names = load(data_dir, "course_names.json", {})
    sha_home, path_home = {}, {}
    for cid, m in man.items():
        for f in m["files"]:
            sha_home.setdefault(f["sha256"], cid)
            if f.get("path"):
                path_home[_same_path(f["path"])] = cid
    roots = _roots(data_dir, man)

    def mark(f):
        here = sha_home.get(f["sha256"])
        if here:
            f.update(state="known", home=here)
        elif _same_path(f["path"]) in path_home:
            f.update(state="changed", home=path_home[_same_path(f["path"])])
        else:
            f.update(state="left" if f["sha256"] in out else "new", home="")
    moved_out = []
    for c in found["courses"]:
        for f in c["files"]:
            mark(f)
        homes = [f["home"] for f in c["files"] if f["home"]]
        into = max(set(homes), key=homes.count) if homes else ""
        if not into:                          # inside the folder of a course we know
            inside = [cid for cid, r in roots.items()
                      if all(_is_inside(f["path"], r) for f in c["files"])]
            into = max(inside, key=lambda cid: len(roots[cid])) if inside else ""
        c["into"] = into
        if not into and any(_plain(n) == _plain(c["name"]) for cid, n in names.items()):
            c["name"] = _other_name(c, set(names.values()))
        c["counts"] = {s: sum(f["state"] == s for f in c["files"]) for s in ("new", "changed", "known", "left")}
    for f in found["unsorted"] + found.get("aside", []):
        mark(f)
        if f["state"] == "new" and "reason" not in f:
            inside = [cid for cid, r in roots.items() if _is_inside(f["path"], r)]
            f["home"] = max(inside, key=lambda cid: len(roots[cid])) if inside else ""
        if f["state"] != "new":
            moved_out.append(f)
    found["unsorted"] = [f for f in found["unsorted"] if f["state"] == "new"]
    found["aside"] = [f for f in found.get("aside", []) if f["state"] == "new"]
    found["settled"] = moved_out
    if embedder is not None:
        _guess(data_dir, found, embedder)
    found["existing"] = [{"id": cid, "name": names.get(cid, cid), "hidden": cid in galaxy.skipped(data_dir)}
                         for cid in registry(data_dir) if cid not in galaxy.SKIP_COURSES]
    return found


def _plain(name: str) -> str:
    return re.sub(r"[\W_]+", " ", name).strip().lower()


def _other_name(c: dict, taken: set) -> str:
    """Two courses called Maths are told apart by their semester, or a number."""
    term = c.get("term") or term_of([f["path"] for f in c["files"]])
    low = {_plain(t) for t in taken}
    for name in ([f"{c['name']} ({term})"] if term else []) + [f"{c['name']} {n}" for n in range(2, 99)]:
        if _plain(name) not in low:
            return name
    return c["name"]


def _guess(data_dir: str, found: dict, embedder) -> None:
    """The course a stray file reads most like, when one stands out."""
    from .intake import _load_emb, _model_tag
    todo = [f for f in found["unsorted"] if not f["home"]]
    if not todo:
        return
    try:
        with np.load(os.path.join(data_dir, "galaxy", galaxy.TOPICS), allow_pickle=False) as z:
            who, hearts = [str(c) for c in z["course"]], z["centroid"]
    except (OSError, ValueError, KeyError):
        return
    cache, tag = os.path.join(data_dir, "intake", "cache"), _model_tag(embedder)
    for f in todo:
        v = _load_emb(cache, f["sha256"], tag)
        if v is None or not len(v) or v.shape[1] != hearts.shape[1]:
            continue
        v = v.mean(axis=0)
        near = hearts @ (v / (np.linalg.norm(v) or 1))
        best: dict = {}
        for cid, s in zip(who, near):
            best[cid] = max(best.get(cid, -1.0), float(s))
        top = sorted(best.items(), key=lambda x: -x[1])
        if top[0][1] > 0.6 and (len(top) == 1 or top[0][1] - top[1][1] > 0.04):
            f["home"] = top[0][0]


def choose(data_dir: str, found: dict, groups: list, strays: list) -> list:
    """Courses for intake.build, from a planned scan and the student's choices.
    groups: [{key, name, into, term}] to keep; strays: [{i, into}] for unsorted
    files, with "aside" for one that did not look like study material."""
    reg, names = registry(data_dir), load(data_dir, "course_names.json", {})
    jobs: dict = {}

    def job(into: str, name: str, term: str = "") -> dict:
        if into in reg:
            return jobs.setdefault(into, {"id": into, "name": names.get(into, into), "files": []})
        key = "new:" + _plain(name)
        low, n, base = {_plain(x) for x in names.values()}, 1, name
        while _plain(name) in low:            # a different course, so a different name
            n += 1
            name = f"{base} {n}"
        return jobs.setdefault(key, {"name": name, "new": True, "files": [], "term": term})
    by_key = {str(c["key"]): c for c in found["courses"]}
    keep = {}
    for g in groups:
        c = by_key.get(str(g["key"]))
        if c is None:
            continue
        for f in c["files"]:
            if f["state"] == "left":
                continue
            j = job(f["home"] or str(g.get("into") or ""), str(g.get("name") or c["name"]).strip()[:60] or c["name"],
                    terms.tidy(str(g.get("term", c.get("term", "")) or "")))
            j["files"].append(f)
        keep[str(g["key"])] = True
    for f in found.get("settled", []):
        if f["home"]:
            job(f["home"], "")["files"].append(f)
    for s in strays:
        i = int(s["i"])
        into = str(s.get("into") or "")
        rows = found.get("aside", []) if s.get("aside") else found["unsorted"]
        if 0 <= i < len(rows) and (into in reg or into.startswith("new:")):
            job(into if into in reg else "", into[4:].strip()[:60] or "Other notes",
                rows[i].get("term", ""))["files"].append(rows[i])
    cache = found["summary"]["cache_dir"]
    return [{**j, "cache_dir": cache} for j in jobs.values() if j["files"]]


def into_one(data_dir: str, found: dict, into: str) -> tuple:
    """(courses for intake.build, names already elsewhere): all of a scan goes
    to one course, because the student said so."""
    names = load(data_dir, "course_names.json", {})
    files, elsewhere, jobs = [], [], {}
    for f in [f for c in found["courses"] for f in c["files"]] + found["unsorted"] + found.get("settled", []):
        if f["state"] in ("known", "changed") and f["home"] != into:
            elsewhere.append({"name": path.name_of(f["rel"]), "course": names.get(f["home"], f["home"])})
            if f["state"] == "changed":
                jobs.setdefault(f["home"], []).append(f)
        else:
            files.append(f)
    jobs[into] = files
    out = load(data_dir, NOTE, {})
    back = [f["sha256"] for f in files if f["sha256"] in out]
    if back:                                  # chosen again by hand: no longer taken out
        save(data_dir, NOTE, {k: v for k, v in out.items() if k not in back})
    cache = found["summary"]["cache_dir"]
    return [{"id": cid, "name": names.get(cid, cid), "files": fs, "cache_dir": cache}
            for cid, fs in jobs.items() if fs], elsewhere


def remember(data_dir: str) -> None:
    """Before the first change: note what an older Madad had already left out."""
    if not os.path.exists(os.path.join(data_dir, SEEN)) and manifests(data_dir):
        check(data_dir)


def seen(data_dir: str, found: dict) -> None:
    """Remember every path a finished build dealt with, so 'new files' means new."""
    paths = set(load(data_dir, SEEN, []))
    for f in [f for c in found.get("courses", []) for f in c["files"]] + found.get("unsorted", []) \
            + found.get("settled", []):
        paths.add(_same_path(f["path"]))
    for bucket in ("aside", "personal", "unsupported", "failed", "duplicates"):
        paths.update(_same_path(f["path"]) for f in found.get(bucket, []) if f.get("path"))
    save(data_dir, SEEN, sorted(paths))


# -- changing what is there ------------------------------------------------------

def _list(data_dir: str, cid: str) -> list:
    m = manifest(data_dir, cid)
    if m is None:
        raise KeyError("Madad does not know where this course's files are. Add its folder again first.")
    return m["files"]


def _cache(data_dir: str) -> str:
    return os.path.join(data_dir, "intake", "cache")


def without(data_dir: str, cid: str, rels: list, forget: bool = True) -> list:
    """A course without some of its files."""
    files = _list(data_dir, cid)
    gone = [f for f in files if f["rel"] in set(rels)]
    if not gone:
        raise KeyError("Those files are not in this course any more.")
    if forget:
        out = load(data_dir, NOTE, {})
        out.update({f["sha256"]: path.name_of(f["rel"]) for f in gone})
        save(data_dir, NOTE, out)
    names = load(data_dir, "course_names.json", {})
    return [{"id": cid, "name": names.get(cid, cid), "exact": True, "cache_dir": _cache(data_dir),
             "files": [f for f in files if f not in gone]}]


def move(data_dir: str, cid: str, rels: list, to: str = "", name: str = "") -> list:
    """Some files of one course go to another, or to a new one called `name`."""
    files, names = _list(data_dir, cid), load(data_dir, "course_names.json", {})
    go = [f for f in files if f["rel"] in set(rels)]
    if not go:
        raise KeyError("Those files are not in this course any more.")
    if to == cid:
        raise KeyError("They are already there.")
    if to:
        if to not in registry(data_dir):
            raise KeyError("That course is gone.")
        target = {"id": to, "name": names.get(to, to), "files": go}
    else:
        if not name.strip():
            raise KeyError("Give the new course a name.")
        target = {"new": True, "name": name.strip()[:60], "files": go}
    stay = [f for f in files if f not in go]
    return [{**target, "cache_dir": _cache(data_dir), "from": [cid]},
            {"id": cid, "name": names.get(cid, cid), "files": stay, "exact": True, "after": True,
             "cache_dir": _cache(data_dir)}]


def join(data_dir: str, cid: str, to: str) -> list:
    """Two courses become one."""
    return move(data_dir, cid, [f["rel"] for f in _list(data_dir, cid)], to)


# -- what has changed on disk ------------------------------------------------------

def check(data_dir: str) -> dict:
    """New, changed, moved and missing files, against the student's folders."""
    from .intake import _sha256
    from .notebook import READABLE
    man, out = manifests(data_dir), load(data_dir, NOTE, {})
    names = load(data_dir, "course_names.json", {})
    stat_sha = load(data_dir, os.path.join("intake", "cache", "hash_index.json"), {})
    known, shas, since = set(), {}, 0.0
    changed, missing = [], []
    for cid, m in man.items():
        since = max(since, os.path.getmtime(os.path.join(data_dir, "intake_manifest", cid + ".json")))
        for f in m["files"]:
            row = {"course": cid, "course_name": names.get(cid, cid), "rel": f["rel"],
                   "name": path.name_of(f["rel"]), "path": f.get("path") or ""}
            known.add(_same_path(f.get("path")))
            try:
                st = os.stat(row["path"])
            except OSError:
                shas[f["sha256"]] = row
                missing.append(row)
                continue
            key = f"{os.path.abspath(row['path'])}|{st.st_size}|{st.st_mtime_ns}"
            if stat_sha.get(key) != f["sha256"]:
                try:
                    if _sha256(row["path"]) != f["sha256"]:
                        changed.append(row)
                except OSError:
                    pass
    was = load(data_dir, SEEN, None)
    old = set(was or [])
    roots = set(_roots(data_dir, man).values())
    roots = {r for r in roots if not any(r != o and _is_inside(r, o) for o in roots)}
    new, moved, looked, aside = [], [], 0, []
    for root in sorted(roots):
        for where, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if not x.startswith((".", "__", "node_modules"))]
            for n in files:
                looked += 1
                p = os.path.join(where, n)
                flat = _same_path(p)
                if os.path.splitext(n)[1].lower() not in READABLE or n.startswith("~$") \
                        or flat in known or flat in old:
                    continue
                try:
                    st = os.stat(p)
                    if was is None and max(st.st_mtime, st.st_ctime) <= since:
                        aside.append(flat)    # left out before paths were remembered
                        continue
                    sha = _sha256(p) if len(new) < 300 else ""
                except OSError:
                    continue
                if sha in shas:               # it only moved
                    moved.append({**shas.pop(sha), "to": p})
                elif sha not in out and not any(f["sha256"] == sha for m in man.values() for f in m["files"]):
                    new.append({"path": p, "name": n})
            if looked > 20000:
                break
    if was is None and man:               # from here on they are remembered
        save(data_dir, SEEN, sorted(aside))
    there = {(m["course"], m["rel"]) for m in moved}
    missing = [m for m in missing if (m["course"], m["rel"]) not in there]
    folders = [r for r in sorted(roots) if any(_is_inside(f["path"], r) for f in new)]
    drives = {os.path.splitdrive(m["path"])[0] for m in missing}        # a USB stick that is not in
    away = sorted(d for d in drives if d and not os.path.exists(d + os.sep))
    missing = [m for m in missing if os.path.splitdrive(m["path"])[0] not in away]
    return {"away": away, "new": new[:200], "changed": changed, "moved": moved, "missing": missing, "folders": folders}


def relocate(data_dir: str, folder: str, cancel=None, progress=None) -> int:
    """Find missing files again inside `folder`, by their contents. No indexing."""
    from .intake import IntakeCancelled, _sha256
    man = manifests(data_dir)
    want: dict = {}
    for cid, m in man.items():
        for f in m["files"]:
            if not os.path.isfile(f.get("path") or ""):
                want.setdefault(f["sha256"], []).append(f)
    kinds = {os.path.splitext(f["rel"])[1].lower() for fs in want.values() for f in fs}
    here = []
    for where, dirs, files in os.walk(folder):
        dirs[:] = [x for x in dirs if not x.startswith((".", "__", "node_modules"))]
        here += [os.path.join(where, n) for n in files if os.path.splitext(n)[1].lower() in kinds]
        if len(here) > 20000:
            break
    names = {path.name_of(f["rel"]).lower() for fs in want.values() for f in fs}
    here.sort(key=lambda p: os.path.basename(p).lower() not in names)      # likely ones first
    found, left = 0, set(want)
    for i, p in enumerate(here):
        if not left:
            break
        if cancel is not None and cancel.is_set():
            raise IntakeCancelled()
        if progress:
            progress(stage="parsing", done=i, total=len(here), detail=os.path.basename(p))
        try:
            sha = _sha256(p)
        except OSError:
            continue
        if sha in left:
            left.discard(sha)
            for f in want[sha]:
                f["path"] = p
                found += 1
    if found:
        for cid, m in man.items():
            save(data_dir, os.path.join("intake_manifest", cid + ".json"), m)
    return found


def settle_moved(data_dir: str, moved: list) -> None:
    """Write down where files that only moved are now."""
    for cid, m in manifests(data_dir).items():
        mine = {x["rel"]: x["to"] for x in moved if x["course"] == cid}
        if mine:
            for f in m["files"]:
                f["path"] = mine.get(f["rel"], f["path"])
            save(data_dir, os.path.join("intake_manifest", cid + ".json"), m)


# -- semesters ---------------------------------------------------------------------

def term_of(paths: list) -> str:
    """"Semester 3", if the folders above most of the files say so."""
    return terms.common([terms.of_path(p) for p in paths])


def all_terms(data_dir: str) -> dict:
    """{course: its semester or ""}: what the student said, else its folders."""
    said, man, roots = load(data_dir, TERMS, {}), manifests(data_dir), load(data_dir, "note_folders.json", {})
    return {cid: said[cid] if cid in said else
            term_of([f.get("path") or "" for f in man[cid]["files"]]) if cid in man else
            terms.of_path(os.path.join(roots.get(cid, ""), "x"))
            for cid in registry(data_dir) if cid not in galaxy.SKIP_COURSES}


def keep_terms(data_dir: str, built: list) -> None:
    """Remember the semester each new course was found in: a zip or a moved
    folder cannot be asked again."""
    said = load(data_dir, TERMS, {})
    new = {b["id"]: b["term"] for b in built if b.get("new") and b.get("term") and b["id"] not in said}
    if new:
        save(data_dir, TERMS, {**said, **new})


def now_term(data_dir: str, of: dict) -> str:
    """The semester being studied: the student's word, else the latest one."""
    hide = galaxy.skipped(data_dir)
    there = {t for c, t in of.items() if t and c not in hide}
    said = load(data_dir, NOW, {}).get("term", "")
    return said if said in there else max(there, key=terms.key, default="")


def set_term(data_dir: str, cids: list, text: str) -> str:
    text, said = terms.tidy(text), load(data_dir, TERMS, {})
    there = registry(data_dir)
    said.update({c: text for c in cids if c in there})
    save(data_dir, TERMS, said)
    return text


def overview(data_dir: str, meta: dict) -> dict:
    """Every course, shown or hidden, with its semester and what is missing."""
    names, of = load(data_dir, "course_names.json", {}), all_terms(data_dir)
    hide, man = galaxy.skipped(data_dir), manifests(data_dir)
    live = {c["id"]: c for c in meta["courses"]}
    rows = []
    for cid, term in of.items():
        files = man.get(cid, {}).get("files", [])
        rows.append({"id": cid, "name": names.get(cid, cid), "hidden": cid in hide, "term": term,
                     "files": len(files) or live.get(cid, {}).get("files", 0), "editable": bool(files),
                     "topics": sum(k["course"] == cid for k in meta["constellations"]),
                     "missing": sum(not os.path.isfile(f.get("path") or "") for f in files)})
    rows.sort(key=lambda r: r["name"].lower())
    rows.sort(key=lambda r: terms.key(r["term"]), reverse=True)
    return {"courses": rows, "left_out": len(load(data_dir, NOTE, {})), "now": now_term(data_dir, of),
            "by_term": galaxy.by_term(data_dir)}


def course(data_dir: str, cid: str, meta: dict, chunks: dict, read: dict) -> dict:
    """One course's files, as the student sees them."""
    reg = registry(data_dir)
    if cid not in reg:
        raise KeyError("That course is gone.")
    m = load(data_dir, os.path.join("intake_manifest", cid + ".json"), None)
    live = next((c for c in meta["courses"] if c["id"] == cid), None)
    stars: dict = {}
    done = set(read.get(cid, []))
    for i, c in enumerate(chunks.get(cid, []) if live else []):
        r = stars.setdefault(c.source_file, {"star": live["offset"] + i, "n": 0, "read": 0})
        r["n"] += 1
        r["read"] += c.chunk_id in done
    listed = {f["rel"]: f for f in m["files"]} if m else {r: {} for r in stars}
    rows = []
    for rel in path.order(list(listed)):
        s = stars.get(rel)
        rows.append({"rel": rel, "name": path.name_of(rel), "title": path.title(rel),
                     "path": listed[rel].get("path") or "", "star": s["star"] if s else -1,
                     "n": s["n"] if s else 0, "read": s["read"] if s else 0,
                     "kind": path.kind(rel, s["n"] if s else 0),
                     "missing": bool(m) and not os.path.isfile(listed[rel].get("path") or "")})
    row = next(r for r in overview(data_dir, meta)["courses"] if r["id"] == cid)
    return {**row, "rows": rows, "shown": live is not None}
