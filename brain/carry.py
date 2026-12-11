"""Keep the student's work attached to their notes while the notes change.

Adding, replacing, moving or removing a file re-indexes a course: passages get
new ids and topics get new keys. `begin` writes down what pointed where,
`end` finds the same words and topics again and moves the student's highlights,
cards, scores and notes onto them. Anything whose passage is truly gone is left
as it was; the notebook still shows it.

The note is kept on disk (changing.json) until it is used, so a crash in the
middle of a change loses nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict

import numpy as np

from . import fsrs, galaxy, memory, path
from .interface_files import read_chunk_file, read_registry

PENDING = "changing.json"
LIKE = 0.35          # word overlap that makes an edited passage the same one


def _load(p: str, default):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _save(p: str, value) -> None:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False)
    os.replace(p + ".tmp", p)


def _print(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).encode()).hexdigest()[:16]


def _words(text: str) -> set:
    return set(text.lower().split())


def card_key(course: str, front: str) -> str:
    return hashlib.sha1(f"{course}|{front.lower()}".encode()).hexdigest()[:12]


def state(data_dir: str, texts: bool = False) -> dict:
    """Every passage and topic as indexed right now."""
    reg = read_registry(os.path.join(data_dir, "registry.json"))
    meta = _load(os.path.join(data_dir, "galaxy", "meta.json"), {"courses": [], "constellations": []})
    labels = np.zeros(0, int)
    try:
        labels = np.fromfile(os.path.join(data_dir, "galaxy", "stars.bin"), dtype=galaxy.STAR_DTYPE)["c"]
    except OSError:
        pass
    place = {c["id"]: c for c in meta["courses"]}
    keys = {memory.key_of(k): k["course"] for k in meta["constellations"]}
    out = {"files": {}, "chunks": {}, "keys": keys}
    for cid, entry in reg.items():
        if cid in galaxy.SKIP_COURSES:
            continue
        man = _load(os.path.join(data_dir, "intake_manifest", cid + ".json"), {"files": []})
        out["files"][cid] = {m["rel"]: m.get("sha256", "") for m in man["files"]}
        try:
            chunks = read_chunk_file(os.path.join(data_dir, entry["index_paths"]["chunks"]))
        except (OSError, KeyError):
            continue
        c, mine = place.get(cid), None
        if c and c["count"] == len(chunks) and c["offset"] + c["count"] <= len(labels):
            mine = labels[c["offset"]:c["offset"] + c["count"]]
        out["chunks"][cid] = [
            [ch.chunk_id, ch.source_file, ch.page_or_slide, _print(ch.text),
             memory.key_of(meta["constellations"][int(mine[i])]) if mine is not None else None]
            + ([ch.text] if texts else []) for i, ch in enumerate(chunks)]
    return out


def _used(data: dict) -> set:
    """(course, passage) pairs the student's work points at."""
    out = {(m["course"], m["chunk"]) for m in data["marks"] + data["cards"]}
    for a in data["answers"]:
        out.update((c["course"], c["chunk"]) for c in a["claims"] if c.get("chunk"))
    for p in data["papers"]:
        for q in p["questions"]:
            out.update((h["course"], h["chunk"]) for h in q["hits"] if h.get("chunk"))
    return out


def begin(data_dir: str, data: dict, cards: list) -> dict:
    """Write down what points where. `cards` is [[course, front, passage]]."""
    now = state(data_dir, texts=True)
    used, texts = _used(data), {}
    for cid, rows in now["chunks"].items():
        for r in rows:
            text = r.pop()
            if (cid, r[0]) in used:
                texts[f"{cid}|{r[0]}"] = text
    before = {**now, "texts": texts, "cards": cards}
    _save(os.path.join(data_dir, PENDING), before)
    return before


def pending(data_dir: str) -> dict | None:
    return _load(os.path.join(data_dir, PENDING), None)


class _Find:
    """Where a passage, a file or a topic of `before` is in `now`."""

    def __init__(self, before: dict, now: dict):
        self.before, self.now = before, now
        self.old = {cid: {r[0]: r for r in rows} for cid, rows in before["chunks"].items()}
        self.ids = {cid: {r[0] for r in rows} for cid, rows in now["chunks"].items()}
        self.by_file: dict = defaultdict(list)
        for cid, rows in now["chunks"].items():
            for r in rows:
                self.by_file[(cid, r[1])].append(r)
        by_sha: dict = {}
        for cid, files in now["files"].items():
            for rel, sha in files.items():
                by_sha.setdefault(sha, (cid, rel))
        self.home: dict = {}
        for cid, files in before["files"].items():
            for rel, sha in files.items():
                here = now["files"].get(cid, {})
                if rel in here:
                    self.home[(cid, rel)] = (cid, rel)
                elif sha and sha in by_sha:
                    self.home[(cid, rel)] = by_sha[sha]
        for cid, rows in before["chunks"].items():     # courses without a manifest
            if cid in now["chunks"]:
                for r in rows:
                    self.home.setdefault((cid, r[1]), (cid, r[1]))
        self._same: dict = {}
        self.topics = self._topics()

    def same(self, cid: str, chunk: str):
        """The passage with exactly the same words, or None."""
        if chunk in self.ids.get(cid, ()):
            return cid, chunk
        r = self.old.get(cid, {}).get(chunk)
        home = self.home.get((cid, r[1])) if r else None
        if home is None:
            return None
        if home not in self._same:
            table: dict = {}
            for x in self.by_file[home]:
                table.setdefault(x[3], []).append(x)
            self._same[home] = table
        found = self._same[home].get(r[3])
        if not found:
            return None
        return home[0], next((x for x in found if x[2] == r[2]), found[0])[0]

    def like(self, cid: str, chunk: str, quote: str = ""):
        """The same passage, or what it became in a new version of the file."""
        hit = self.same(cid, chunk)
        r = self.old.get(cid, {}).get(chunk)
        if hit or r is None or (cid, r[1]) not in self.home:
            return hit
        home = self.home[(cid, r[1])]
        rows = self.by_file[home]
        lines = [" ".join(x.split()) for x in quote.split("\n") if x.strip()]
        if lines:
            for x in rows:
                flat = " ".join(x[5].split())
                if all(line in flat for line in lines):
                    return home[0], x[0]
        was = _words(self.before["texts"].get(f"{cid}|{chunk}", ""))
        if not was or not rows:
            return None
        score, best = max(((len(was & _words(x[5])) / len(was | _words(x[5])), x[0]) for x in rows),
                          key=lambda t: t[0])
        return (home[0], best) if score >= LIKE else None

    def _topics(self) -> dict:
        """{old key: new key} for topics whose key changed."""
        now_key = {(cid, r[0]): r[4] for cid, rows in self.now["chunks"].items() for r in rows}
        count: dict = defaultdict(Counter)
        for cid, rows in self.before["chunks"].items():
            for r in rows:
                if r[4] and (hit := self.same(cid, r[0])) and now_key.get(hit):
                    count[r[4]][now_key[hit]] += 1
        return {k: count[k].most_common(1)[0][0] for k in self.before["keys"]
                if k not in self.now["keys"] and count.get(k)}

    def course(self, cid: str) -> str:
        """Where a course went when it was joined to another."""
        if cid in self.now["chunks"] or cid not in self.before["chunks"]:
            return cid
        went = Counter(h[0] for (c, _), h in self.home.items() if c == cid)
        return went.most_common(1)[0][0] if went else cid

    def stops(self) -> dict:
        out = {}
        for (c, rel), (c2, rel2) in self.home.items():
            if (c, rel) != (c2, rel2):
                out[path.stop_id(c, rel)] = path.stop_id(c2, rel2)
        stayed = {k: k for k, c in self.before["keys"].items() if self.now["keys"].get(k, c) != c}
        for k, k2 in {**self.topics, **stayed}.items():
            c, c2 = self.before["keys"][k], self.now["keys"][k2]
            out[path.stop_id(c, k)] = path.stop_id(c2, k2)
        return out


def _rewrite(data: dict, f: _Find, before: dict) -> dict:
    """Move everything in desk.json. Returns {old card key: new card key}."""
    for k, k2 in f.topics.items():
        if k in data["notes"]:
            text = data["notes"].pop(k)
            data["notes"][k2] = f"{data['notes'][k2]}\n\n{text}" if data["notes"].get(k2) else text
    for m in data["marks"]:
        hit = f.like(m["course"], m["chunk"], m["quote"])
        if hit:
            m["course"], m["chunk"] = hit
    for m in data["cards"]:
        hit = f.like(m["course"], m["chunk"])
        if hit:
            m["course"], m["chunk"] = hit
    for a in data["answers"]:
        for c in a["claims"]:
            hit = f.like(c["course"], c["chunk"]) if c.get("chunk") else None
            if hit:
                c["course"], c["chunk"] = hit
                a["course"] = hit[0]
    for p in data["papers"]:
        p["course"] = f.course(p.get("course") or "")
        for q in p["questions"]:
            for x in q["hits"]:
                hit = f.like(x["course"], x["chunk"]) if x.get("chunk") else None
                if hit:
                    x["course"], x["chunk"] = hit
    read: dict = {}
    for cid, ids in data["read"].items():
        for i in ids:
            c2, i2 = f.same(cid, i) or (cid, i)
            if i2 not in read.setdefault(c2, []):
                read[c2].append(i2)
    data["read"] = read

    stops = f.stops()

    def stop(sid: str) -> str:
        for a, b in stops.items():
            if sid.startswith(a):
                return b + sid[len(a):]
        return sid
    for x in data["sessions"]:
        x["topic"] = f.topics.get(x["topic"], x["topic"])
        if x.get("stop"):
            x["stop"] = stop(x["stop"])
    data["skipped"] = [stop(s) for s in data["skipped"]]
    for cid in list(data["order"]):
        ids = [stop(s) for s in data["order"].pop(cid)]
        data["order"].setdefault(f.course(cid), ids)
    for cid in list(data["exams"]):
        date = data["exams"].pop(cid)
        data["exams"].setdefault(f.course(cid), date)
    for x in data["deadlines"]:
        x["course"] = f.course(x["course"]) if x.get("course") else ""
    if data.get("path"):                  # topic numbers shift; a whole course does not
        if data["path"].get("topics"):
            data["path"] = None
        else:
            data["path"]["course"] = f.course(data["path"]["course"])
    data["flagged"] = [f"{g}@{f.topics.get(k, k)}" if k else g
                       for g, _, k in (x.partition("@") for x in data["flagged"])]
    moved = {}
    for cid, front, chunk in before.get("cards", []):
        hit = f.like(cid, chunk)
        if hit and hit[0] != cid:
            moved[card_key(cid, front)] = card_key(hit[0], front)
    data["hidden_cards"] = [moved.get(k, k) for k in data["hidden_cards"]]
    data["edited_cards"] = {moved.get(k, k): v for k, v in data["edited_cards"].items()}
    return moved


def _merge_states(data_dir: str, store: str, names: dict) -> None:
    if not names:
        return
    states = fsrs.load_states(store, data_dir)
    changed = False
    for k, k2 in names.items():
        if k in states:
            mine, changed = states.pop(k), True
            if states.get(k2, {}).get("last_ts", -1) < mine.get("last_ts", 0):
                states[k2] = mine
    if changed:
        fsrs.save_states(store, states, data_dir)


def end(data_dir: str, before: dict, data: dict) -> dict:
    """Move the student's work. `data` is the desk's dict, changed in place; the
    caller saves it. Returns the topic keys that did not exist before."""
    f = _Find(before, state(data_dir, texts=True))
    moved = _rewrite(data, f, before)
    _merge_states(data_dir, memory.STORE, f.topics)
    _merge_states(data_dir, "cards", moved)
    log = os.path.join(data_dir, "personal", "quiz_log.jsonl")
    if os.path.exists(log):
        out, touched = [], False
        with open(log, encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                k2 = f.topics.get(row.get("topic"), row.get("topic"))
                if k2 in f.now["keys"] and (k2, f.now["keys"][k2]) != (row.get("topic"), row.get("course")):
                    row.update(topic=k2, course=f.now["keys"][k2])
                    touched = True
                out.append(json.dumps(row, ensure_ascii=False))
        if touched:
            with open(log + ".tmp", "w", encoding="utf-8") as fh:
                fh.write("".join(x + "\n" for x in out))
            os.replace(log + ".tmp", log)
    return {"moved": f.topics,
            "new": [k for k in f.now["keys"] if k not in before["keys"] and k not in f.topics.values()]}


def done(data_dir: str) -> None:
    try:
        os.remove(os.path.join(data_dir, PENDING))
    except OSError:
        pass
