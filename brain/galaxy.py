"""The knowledge galaxy: every indexed passage placed as one star.

Layout is hierarchical PCA (reusing the from-scratch PCA and k-means in
discovery.py): courses sit on a spiral, a course's constellations are placed
by the PCA of their k-means centroids, and stars are placed by the PCA of
their residual inside the constellation. So nearness is meaningful WITHIN a
course (it comes from the embeddings); the spiral arm a course sits on is
presentation only.

Output: data/galaxy/stars.bin (little-endian float32 x,y,z + uint16
constellation, 14 bytes a star, course order then chunk order) and meta.json.
Both are derived caches, safe to delete, never shipped in .madad packages.

    python -m brain.galaxy [--data-dir data]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os

import numpy as np

from . import topics
from .discovery import kmeans, pca_reduce
from .interface_files import read_chunk_file, read_embedding_file, read_registry

VERSION = 2
SKIP_COURSES = {"DEMO"}
STAR_DTYPE = np.dtype([("p", "<f4", (3,)), ("c", "<u2")])


def _unit_ranks(X: np.ndarray) -> np.ndarray:
    """Soften each axis to a bell-ish spread so outliers don't dominate."""
    X = X - X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return np.tanh(X / sd * 0.55)


def _pca3(X: np.ndarray, seed: int) -> np.ndarray:
    out = np.zeros((X.shape[0], 3))
    k = min(3, X.shape[0] - 1, X.shape[1])
    if k >= 1:
        out[:, :k] = pca_reduce(X, n_components=k, iters=40, seed=seed)[:, :k]
    return _unit_ranks(out)


TOPICS = "topics.npz"


def _old_keys(out: str, loaded: list) -> dict:
    """{course: [(review key, unit centroid)]} of the galaxy being replaced, so
    a student's history follows a topic even when its name or edges change."""
    try:
        with np.load(os.path.join(out, TOPICS), allow_pickle=False) as z:
            old: dict = {}
            for course, key, v in zip(z["course"], z["key"], z["centroid"]):
                old.setdefault(str(course), []).append((str(key), v))
            return old
    except (OSError, ValueError, KeyError):
        pass
    try:                          # a galaxy from before keys were kept
        with open(os.path.join(out, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        labels = np.fromfile(os.path.join(out, "stars.bin"), dtype=STAR_DTYPE)["c"]
    except (OSError, ValueError):
        return {}
    sizes, old = {c["id"]: c for c in meta["courses"]}, {}
    for course, _, X in loaded:
        c = sizes.get(course)
        if c is None or c["count"] != len(X):
            continue
        mine = labels[c["offset"]:c["offset"] + c["count"]]
        for k in sorted(set(int(v) for v in mine)):
            v = X[mine == k].mean(axis=0)
            old.setdefault(course, []).append(
                (f"{course}/{meta['constellations'][k]['name']}", v / (np.linalg.norm(v) or 1)))
    return old


def skipped(data_dir: str) -> set:
    """Courses the student has hidden, plus the built-in sample."""
    try:
        with open(os.path.join(data_dir, "hidden_courses.json"), encoding="utf-8") as f:
            return SKIP_COURSES | {str(x) for x in json.load(f)}
    except (OSError, ValueError):
        return set(SKIP_COURSES)


PASSAGES = "passages.npy"
NEW_TOPIC = 12               # passages unlike every topic before they make a new one


def _prints(chunks: list) -> np.ndarray:
    return np.array([int.from_bytes(hashlib.blake2b(c.text.encode("utf-8"), digest_size=8).digest(), "little")
                     for c in chunks], dtype=np.uint64)


def note_passages(data_dir: str, meta: dict, chunks: dict) -> None:
    """For a sky drawn by an older Madad: remember which passage is which star,
    so that the next change does not redraw it."""
    p = os.path.join(data_dir, "galaxy", PASSAGES)
    if meta["courses"] and not os.path.exists(p) and all(
            len(chunks.get(c["id"], ())) == c["count"] for c in meta["courses"]):
        np.save(p + ".tmp.npy", np.concatenate([_prints(chunks[c["id"]]) for c in meta["courses"]]))
        os.replace(p + ".tmp.npy", p)


def _previous(out: str) -> dict | None:
    """The galaxy being replaced: which passage was which star."""
    try:
        with open(os.path.join(out, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        stars = np.fromfile(os.path.join(out, "stars.bin"), dtype=STAR_DTYPE)
        prints = np.load(os.path.join(out, PASSAGES), allow_pickle=False)
    except (OSError, ValueError):
        return None
    if meta.get("version") != VERSION or len(stars) != len(prints) or len(stars) != meta["stars"] \
            or not all(k.get("key") for k in meta["constellations"]):
        return None
    row = {c["id"]: {int(v): c["offset"] + i for i, v in enumerate(prints[c["offset"]:c["offset"] + c["count"]])}
           for c in meta["courses"]}
    return {"meta": meta, "pos": stars["p"], "label": stars["c"].astype(int), "row": row,
            "centre": {c["id"]: np.array(c["pos"]) for c in meta["courses"]},
            "owner": {c["id"]: i for i, c in enumerate(meta["courses"])}}


def _steady(course: str, chunks: list, X: np.ndarray, size: float, prev: dict, gone: list, seed: int):
    """Keep a course's topics and stars where they are, and add only what is new.

    One new lecture must not redraw the student's sky or rename their topics.
    Returns (topic of each passage, positions about the centre, the topics), or
    None when so much is new that the course deserves a fresh look."""
    rows = dict(prev["row"].get(course, {}))
    for g in gone:                                # a course that was joined to this one
        for k, v in prev["row"][g].items():
            rows.setdefault(k, v)
    old = np.array([rows.get(int(v), -1) for v in _prints(chunks)])
    known, new = np.where(old >= 0)[0], np.where(old < 0)[0]
    if len(known) < 0.65 * len(chunks):
        return None
    was, cons = prev["label"][old[known]], prev["meta"]["constellations"]
    names = sorted(set(int(v) for v in was))
    at = {v: i for i, v in enumerate(names)}
    assign = np.full(len(chunks), -1)
    assign[known] = [at[int(v)] for v in was]
    U = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    hearts = np.vstack([U[assign == i].mean(axis=0) for i in range(len(names))])
    hearts /= np.maximum(np.linalg.norm(hearts, axis=1, keepdims=True), 1e-9)
    pos = np.zeros((len(chunks), 3))
    home = np.empty((len(chunks), 3))
    centres = {i: c for i, c in enumerate(prev["meta"]["courses"])}
    for i, c in centres.items():
        mine = known[(old[known] >= c["offset"]) & (old[known] < c["offset"] + c["count"])]
        home[mine] = prev["centre"][c["id"]]
    pos[known] = prev["pos"][old[known]] - home[known]
    groups = [{**{k: cons[v][k] for k in ("name", "key", "titled", "terms")},
               "pos": np.array(cons[v]["pos"]) - prev["centre"][cons[v]["course"]]} for v in names]
    rng = np.random.RandomState(seed)
    if len(new):
        S = U[new] @ hearts.T
        best = S.argmax(axis=1)
        assign[new] = best
        floor = np.percentile((U[known] * hearts[assign[known]]).sum(axis=1), 5)
        odd = new[(S.max(axis=1) < floor) & np.array([topics.is_prose(chunks[j].text) for j in new])]
        if len(odd) >= NEW_TOPIC:
            assign[odd] = len(names)
            labels = topics.key_phrases([c.text for c in chunks], assign)
            name, n = topics.plain_name(labels.get(len(names), []), "New notes"), 1
            taken, base = {g["name"].lower() for g in groups}, name
            while name.lower() in taken:
                n += 1
                name = f"{base} ({n})"
            # Out past the topic furthest from the others, where there is room.
            turn = rng.normal(size=3)
            hub = turn / np.linalg.norm(turn) * size * np.array([1.0, 0.45, 1.0])
            groups.append({"name": name, "key": None, "titled": False,
                           "terms": labels.get(len(names), [])[:6], "pos": hub})
            spread = size * (0.16 + 0.42 * math.sqrt(len(odd) / len(chunks)))
            pos[odd] = hub + _pca3(X[odd], seed=seed) * spread * np.array([1, .62, 1])
        for j in new:
            mates = known[assign[known] == assign[j]]
            if len(mates):                        # beside the passage it is most like
                pos[j] = pos[mates[int((U[mates] @ U[j]).argmax())]] + rng.normal(0, size * 0.02, 3)
    return assign, pos, groups


BY_TERM = "sky.json"


def by_term(data_dir: str) -> bool:
    """Does this sky keep each semester's courses together?"""
    try:
        with open(os.path.join(data_dir, "galaxy", BY_TERM), encoding="utf-8") as f:
            return json.load(f).get("by") == "semester"
    except (OSError, ValueError, AttributeError):
        return False


def term_places(of: dict, size: dict) -> dict:
    """{course: its place}, one cluster of courses for each semester. Semesters
    sit on a spiral from the first outwards, so a new one moves none of them
    (unless it is the largest yet, and everything spreads out to make room)."""
    from . import terms
    rows: dict = {}
    for cid in sorted(of):
        rows.setdefault(of[cid], []).append(cid)
    order = sorted(rows, key=lambda t: (not t, terms.key(t)))          # unknown ones last
    ring = {}
    for t, cs in rows.items():
        big = max(size[c] for c in cs)
        ring[t] = 0.0 if len(cs) == 1 else max(big * 1.2, big * 1.12 / math.sin(math.pi / len(cs)))
    step = 1.7 * max(ring[t] + max(size[c] for c in cs) for t, cs in rows.items())
    out = {}
    for k, t in enumerate(order):
        a, r = k * 2.399963, step * math.sqrt(k + 0.45)
        hub = np.array([math.cos(a) * r, 0.0, math.sin(a) * r])
        for i, c in enumerate(rows[t]):
            b = a + 2 * math.pi * i / len(rows[t])
            out[c] = hub + np.array([math.cos(b) * ring[t], math.sin(i * 1.7) * 5.0, math.sin(b) * ring[t]])
    return out


def arrange(data_dir: str, start: bool = False) -> bool:
    """Move each course, with all its stars, to its semester. Topics, names and
    everything the student did stay as they are."""
    from . import shelf
    out = os.path.join(data_dir, "galaxy")
    if start:
        with open(os.path.join(out, BY_TERM), "w", encoding="utf-8") as f:
            json.dump({"by": "semester"}, f)
    if not by_term(data_dir):
        return False
    with open(os.path.join(out, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    stars = np.fromfile(os.path.join(out, "stars.bin"), dtype=STAR_DTYPE)
    reg = read_registry(os.path.join(data_dir, "registry.json"))
    size = {c: 8.5 + 11.0 * math.sqrt(e["chunk_count"] / 7000) for c, e in reg.items()}
    places = term_places(shelf.all_terms(data_dir), size)
    moved = {}
    for c in meta["courses"]:
        go = places[c["id"]] - np.array(c["pos"])
        moved[c["id"]] = go
        stars["p"][c["offset"]:c["offset"] + c["count"]] += go.astype(np.float32)
        c["pos"] = [round(float(v), 2) for v in places[c["id"]]]
    for k in meta["constellations"]:
        k["pos"] = [round(float(v), 2) for v in np.array(k["pos"]) + moved[k["course"]]]
    for cid, h in meta.get("homes", {}).items():
        if cid in places:
            h["pos"] = [round(float(v), 2) for v in places[cid]]
    meta["arranged"] = True
    tmp = os.path.join(out, "stars.bin.tmp")
    stars.tofile(tmp)
    os.replace(tmp, os.path.join(out, "stars.bin"))
    save_meta(data_dir, meta)
    return True


def _free_places(n: int, taken: list) -> list:
    """Places on the spiral for new courses, as far from the others as it gets."""
    total, out = len(taken) + n, []
    slots = []
    for i in range(total + 6):
        radius = 22 + 74 * math.sqrt(min(1.0, (i + 0.35) / total))
        slots.append(np.array([math.cos(i * 2.399963) * radius, math.sin(i * 1.7) * 7.0,
                               math.sin(i * 2.399963) * radius]))
    used = list(taken)
    for _ in range(n):
        best = max(slots, key=lambda p: min((float(np.linalg.norm(p - q)) for q in used), default=1.0))
        used.append(best)
        out.append(best)
    return out


def build(data_dir: str = "data", on_progress=print) -> dict:
    registry = read_registry(os.path.join(data_dir, "registry.json"))
    loaded, hide = [], skipped(data_dir)
    for course, entry in sorted(registry.items()):
        if course in hide:
            continue
        paths = {k: os.path.join(data_dir, v)
                 for k, v in entry["index_paths"].items()}
        loaded.append((course, read_chunk_file(paths["chunks"]),
                       read_embedding_file(paths["embeddings"])))
    # Big courses alternate with small ones so the spiral looks balanced.
    by_size = sorted(loaded, key=lambda r: -len(r[1]))
    half = (len(by_size) + 1) // 2
    order = [r for pair in zip(by_size[:half],
                               by_size[half:][::-1] + [None] * half)
             for r in pair if r is not None]

    out = os.path.join(data_dir, "galaxy")
    prev = _previous(out)
    stay = [r for r in order if prev and r[0] in prev["owner"]]
    places: dict = {}
    if prev and len(stay) >= max(1, len(order) / 2):      # the sky the student knows stays put
        stay.sort(key=lambda r: prev["owner"][r[0]])
        fresh = [r for r in order if r[0] not in prev["owner"]]
        places = {r[0]: prev["centre"][r[0]] for r in stay}
        for r in fresh:                          # one that was hidden goes back where it was
            at = prev["meta"].get("homes", {}).get(r[0], {}).get("pos")
            if at and all(np.linalg.norm(np.array(at) - p) > 12 for p in places.values()):
                places[r[0]] = np.array(at)
        fresh = [r for r in fresh if r[0] in places] + [r for r in fresh if r[0] not in places]
        new = [r for r in fresh if r[0] not in places]
        places.update(zip((r[0] for r in new), _free_places(len(new), list(places.values()))))
        order = stay + fresh
    gone = [c for c in prev["owner"] if c not in registry] if prev else []
    old, titles = _old_keys(out, loaded), {}
    try:                          # a title, the model's or the student's, outlives a rebuild
        with open(os.path.join(out, "meta.json"), encoding="utf-8") as f:
            was = json.load(f)
            titles = {**was.get("kept_titles", {}),
                      **{k.get("key"): k["name"] for k in was["constellations"] if k.get("titled")}}
    except (OSError, ValueError, KeyError):
        pass
    stars, courses, constellations, hearts = [], [], [], []
    offset = 0
    for i, (course, chunks, X) in enumerate(order):
        if len(chunks) != X.shape[0]:
            raise ValueError(f"{course}: chunk/embedding mismatch, re-ingest")
        n = len(chunks)
        on_progress(f"[{i + 1}/{len(order)}] {course}: {n} stars")
        X = np.asarray(X, dtype=np.float32)
        size = 8.5 + 11.0 * math.sqrt(n / 7000)
        if course in places:
            centre = places[course]
        kept = _steady(course, chunks, X, size, prev, gone, i) if prev and course in prev["row"] else None
        if kept:
            assign, pos, groups = kept
            first = len(constellations)
            block = np.zeros(n, dtype=STAR_DTYPE)
            block["p"] = pos + centre
            block["c"] = assign + first
            stars.append(block)
            here = {g["key"] for g in groups}
            for c, g in enumerate(groups):
                heart = X[assign == c].mean(axis=0)
                key = g["key"] or f"{course}/{g['name']}"
                while g["key"] is None and key in here:
                    key += "+"
                hearts.append((course, key, heart / (np.linalg.norm(heart) or 1)))
                constellations.append({
                    "id": first + c, "course": course, "key": key, "name": g["name"],
                    "titled": g["titled"], "terms": g["terms"], "size": int((assign == c).sum()),
                    "pos": [round(float(v), 2) for v in centre + g["pos"]]})
            courses.append({"id": course, "offset": offset, "count": n,
                            "files": len({c.source_file for c in chunks}),
                            "pos": [round(float(v), 2) for v in centre], "radius": round(size, 2)})
            offset += n
            continue
        if n >= 3:
            Xr = pca_reduce(X, n_components=max(1, min(12, X.shape[1], n - 1)), iters=40)
        else:                                     # 1-2 chunks: nothing to project
            Xr = np.zeros((n, 1))
        k = int(max(3, min(14, round(math.sqrt(n) / 6))))
        k = max(1, min(k, n // 4))                # tiny courses: few/one group
        # Pages of digits, symbols or contents carry no topic. They join the
        # nearest group afterwards instead of forming groups called "Page".
        prose = np.array([topics.is_prose(c.text) for c in chunks])
        if prose.sum() < max(40, 4 * k):
            prose[:] = True
        assign = np.zeros(n, dtype=int)
        if k > 1:
            assign[prose], centres, _ = kmeans(Xr[prose], k, seed=0, max_iter=40)
            rest = np.where(~prose)[0]
            if len(rest):
                hub = np.vstack([Xr[prose][assign[prose] == c].mean(axis=0)
                                 if (assign[prose] == c).any() else np.full(Xr.shape[1], 1e9)
                                 for c in range(k)])
                assign[rest] = ((Xr[rest][:, None] - hub[None]) ** 2).sum(-1).argmin(1)
        _, assign = np.unique(assign, return_inverse=True)   # drop empty groups
        k = int(assign.max()) + 1
        rows = np.where(prose)[0]
        labels = topics.key_phrases([chunks[j].text for j in rows], assign[rows])

        angle = i * 2.399963                      # golden angle
        radius = 22 + 74 * math.sqrt((i + 0.35) / len(order))
        if course not in places:
            centre = np.array([math.cos(angle) * radius,
                               math.sin(i * 1.7) * 7.0,
                               math.sin(angle) * radius])
        centroids = np.vstack([Xr[assign == c].mean(axis=0) for c in range(k)])
        hubs = _pca3(centroids, seed=i) * size
        rng = np.random.RandomState(i)
        pos = np.zeros((n, 3))
        used_names: set = set()
        used_keys: set = set()
        for c in range(k):
            m = np.where(assign == c)[0]
            spread = size * (0.16 + 0.42 * math.sqrt(len(m) / n))
            pos[m] = (hubs[c] + _pca3(Xr[m] - centroids[c], seed=c) * spread
                      + rng.normal(0, spread * 0.17, (len(m), 3)))
            heart = X[m].mean(axis=0)
            heart = heart / (np.linalg.norm(heart) or 1)
            best = labels.get(c, [])
            name = topics.plain_name(best, "Mixed notes")
            if name.lower() in used_names:
                name = f"{name} ({c + 1})"
            used_names.add(name.lower())
            near = sorted(((float(v @ heart), key) for key, v in old.get(course, [])
                           if key not in used_keys), reverse=True)
            key = near[0][1] if near and near[0][0] > 0.9 else f"{course}/{name}"
            while key in used_keys:
                key += "+"
            used_keys.add(key)
            titled = key in titles
            if titled:
                name = titles[key]
            hearts.append((course, key, heart))
            constellations.append({
                "id": len(constellations), "course": course, "key": key,
                "name": name, "titled": titled, "terms": best[:6], "size": int(len(m)),
                "pos": [round(float(v), 2) for v in centre + hubs[c] * [1, 0.62, 1]]})
        pos[:, 1] *= 0.62          # a disc, seen at an angle
        block = np.zeros(n, dtype=STAR_DTYPE)
        block["p"] = pos + centre
        block["c"] = assign + (len(constellations) - k)
        stars.append(block)
        courses.append({"id": course, "offset": offset, "count": n,
                        "files": len({c.source_file for c in chunks}),
                        "pos": [round(float(v), 2) for v in centre],
                        "radius": round(size, 2)})
        offset += n

    # A course keeps its colour and its place, even while it is hidden.
    homes = dict(prev["meta"].get("homes", {})) if prev else {}
    if prev and not homes:
        homes = {c["id"]: {"hue": i, "pos": c["pos"]} for i, c in enumerate(prev["meta"]["courses"])}
    homes = {c: v for c, v in homes.items() if c in registry}
    for c in courses:
        hue = homes.get(c["id"], {}).get("hue")
        while hue is None or any(x.get("hue") == hue for x in courses):
            hue = min(set(range(len(homes) + len(courses) + 1)) - {v["hue"] for v in homes.values()}
                      - {x.get("hue") for x in courses})
        c["hue"] = hue
        homes[c["id"]] = {"hue": hue, "pos": c["pos"]}

    os.makedirs(out, exist_ok=True)
    # A hidden course keeps its topics, for the day it is shown again.
    here = {c for c, _, _ in loaded}
    if any(len(X) and c in here for c, _, X in loaded):
        wide = len(hearts[0][2]) if hearts else 0
        hearts += [(course, key, v) for course, rows in old.items() if course in registry and course not in here
                   for key, v in rows if len(v) == wide]
    if hearts:
        tmp = os.path.join(out, "tmp_" + TOPICS)
        np.savez(tmp, course=np.array([h[0] for h in hearts]),
                 key=np.array([h[1] for h in hearts]),
                 centroid=np.vstack([h[2] for h in hearts]).astype(np.float32))
        os.replace(tmp, os.path.join(out, TOPICS))
    tmp = os.path.join(out, "tmp_" + PASSAGES)
    np.save(tmp, np.concatenate([_prints(chunks) for _, chunks, _ in order]) if order
            else np.zeros(0, dtype=np.uint64))
    os.replace(tmp, os.path.join(out, PASSAGES))
    meta = {"version": VERSION, "stars": offset, "courses": courses,
            "constellations": constellations,
            "homes": homes,
            "kept_titles": {k: n for k, n in titles.items() if k in {h[1] for h in hearts}}}
    for name, data in (("stars.bin", (np.concatenate(stars) if stars
                                      else np.zeros(0, dtype=STAR_DTYPE)).tobytes()),
                       ("meta.json", json.dumps(meta).encode("utf-8"))):
        tmp = os.path.join(out, name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, os.path.join(out, name))
    # A sky drawn for the first time, over several semesters, is drawn by them.
    if len(courses) >= 3 and not prev and not by_term(data_dir):
        from . import shelf
        of = shelf.all_terms(data_dir)
        if len({of.get(c["id"]) for c in courses if of.get(c["id"])}) >= 2:
            with open(os.path.join(out, BY_TERM), "w", encoding="utf-8") as f:
                json.dump({"by": "semester"}, f)
    if by_term(data_dir) and courses:
        arrange(data_dir)
        with open(os.path.join(out, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
    return meta


def export_topics(data_dir: str) -> dict:
    """Topic keys, hearts and titles, so a student's history finds its topics
    again on another computer."""
    out = os.path.join(data_dir, "galaxy")
    try:
        with open(os.path.join(out, "meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        meta = {"constellations": []}
    titles = {**meta.get("kept_titles", {}), **{k.get("key"): k["name"] for k in meta["constellations"]
                                                if k.get("titled") and k.get("key")}}
    return {"titles": titles, "topics": [[course, key, [round(float(x), 4) for x in v]]
            for course, rows in _old_keys(out, []).items() for key, v in rows]}


def checked_topics(doc) -> dict | None:
    """A backup's topics, or None if they are not usable."""
    try:
        rows = [(str(c), str(k), np.asarray(v, np.float32)) for c, k, v in doc["topics"]]
        titles = {str(k): str(v)[:120] for k, v in doc["titles"].items()}
        ok = rows and len({v.shape for _, _, v in rows}) == 1 and rows[0][2].ndim == 1 \
            and all(np.isfinite(v).all() for _, _, v in rows)
        return {"rows": rows, "titles": titles} if ok else None
    except (TypeError, ValueError, KeyError, AttributeError):
        return None


def import_topics(data_dir: str, topics: dict) -> None:
    """Use a backup's topics as the ones to recognise, then place the stars."""
    registry = read_registry(os.path.join(data_dir, "registry.json"))
    if not set(registry) - skipped(data_dir):
        return
    out = os.path.join(data_dir, "galaxy")
    os.makedirs(out, exist_ok=True)
    theirs = {c for c, _, _ in topics["rows"]}
    wide = len(topics["rows"][0][2])
    rows = topics["rows"] + [(c, k, v) for c, old in _old_keys(out, []).items() if c not in theirs
                             for k, v in old if len(v) == wide]
    np.savez(os.path.join(out, TOPICS), course=np.array([r[0] for r in rows]),
             key=np.array([r[1] for r in rows]), centroid=np.vstack([r[2] for r in rows]).astype(np.float32))
    path = os.path.join(out, "meta.json")
    try:
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        meta = {"version": VERSION, "stars": 0, "courses": [], "constellations": []}
    # The backup's titles win over the ones here.
    for k in meta["constellations"]:
        k["titled"] = k.get("titled") and k.get("key") not in topics["titles"]
    meta["kept_titles"] = {**meta.get("kept_titles", {}), **topics["titles"]}
    try:
        os.remove(os.path.join(out, PASSAGES))          # look again, with these topics in mind
    except OSError:
        pass
    save_meta(data_dir, meta)
    build(data_dir, on_progress=lambda m: None)


def save_meta(data_dir: str, meta: dict) -> None:
    path = os.path.join(data_dir, "galaxy", "meta.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(meta, f)
    os.replace(path + ".tmp", path)


def title_topics(data_dir: str, meta: dict, chunks: dict, labels: np.ndarray, slm,
                 name_of=lambda c: c, stop=lambda: False) -> bool:
    """Give topics readable titles with the local model. Resumable: each title
    is saved. A topic whose title fails its checks keeps its plain name."""
    for c in meta["courses"]:
        cid = c["id"]
        mine = [k for k in meta["constellations"] if k["course"] == cid]
        taken = {k["name"].lower() for k in mine}
        for k in mine:
            if k.get("titled"):
                continue
            if stop():
                return False
            at = np.where(labels[c["offset"]:c["offset"] + c["count"]] == k["id"])[0]
            found = [chunks[cid][int(i)].text for i in at]
            # The passages that use most of the topic's own phrases speak for it.
            found = sorted((t for t in found if topics.is_prose(t)),
                           key=lambda t: -sum(p in t.lower() for p in k["terms"]))
            new = None
            for tries in (found[:40], found[3:40], found[40:80]):
                if tries and k["terms"] and new is None:
                    new = topics.title(slm, name_of(cid), k["terms"], tries, taken)
            if new:
                taken.discard(k["name"].lower())
                taken.add(new.lower())
                k["name"] = new
            k["titled"] = True
            save_meta(data_dir, meta)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    meta = build(ap.parse_args().data_dir)
    print(f"{meta['stars']} stars, {len(meta['constellations'])} constellations")


if __name__ == "__main__":
    main()
