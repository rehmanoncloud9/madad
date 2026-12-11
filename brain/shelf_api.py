"""Web routes for adding notes and arranging courses. One background job at a
time; the page polls it. What a change means is decided in shelf.py."""

from __future__ import annotations

import os
import re
import time

from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from . import galaxy, intake, library, parsers, shelf

BIGGEST = 300 * 1024 * 1024


def news(S, report: dict, made: dict) -> list:
    """What a build changed, as stars and topics the page can point at."""
    out, names = [], shelf.load(S.data_dir, "course_names.json", {})
    for b in report["built"]:
        cid, first = b["id"], {}
        live = next((c for c in S.meta["courses"] if c["id"] == cid), None)
        for i, c in enumerate(S.chunks.get(cid, []) if live else []):
            first.setdefault(c.source_file, []).append(live["offset"] + i)
        rows = lambda rels: [{"name": shelf.path.title(r), "stars": first[r][:40], "n": len(first[r])}
                             for r in rels if r in first]
        out.append({"id": cid, "name": names.get(cid, b["name"]), "new": b["new"], "files": b["files"],
                    "added": rows(b["added"]), "changed": rows(b["changed"]),
                    "removed": [shelf.path.title(r) for r in b["removed"]],
                    "topics": [] if b["new"] else [{"id": k["id"], "name": k["name"]} for k in S.meta["constellations"]
                                                   if k["course"] == cid and k.get("key") in made["new"]]})
    return out


def add_routes(app, S) -> None:
    job = S.job = library.Job()
    box: dict = {"scan": None}                  # the scan waiting for the student's choices

    def embedder():
        from .nn import shared
        return shared(S.data_dir)

    def bad(text: str, code: int = 400):
        return JSONResponse({"error": text}, code)

    def left(found: dict) -> dict:
        return {k: [{"name": x.get("name") or x.get("rel", ""), "reason": x.get("reason", "")} for x in found.get(k, [])]
                for k in ("unsorted", "aside", "duplicates", "personal", "unsupported", "failed")}

    def change(work, progress, cancel, extra=None) -> dict:
        """Run one change to the notes and carry the student's work across it."""
        shelf.remember(S.data_dir)
        hold = {"before": S.begin_change(), "shown": 0.0}

        def preview(_report):
            # The first course at once, then at most every three minutes.
            if time.time() - hold["shown"] > 180:
                galaxy.build(S.data_dir, on_progress=lambda m: None)
                S.end_change(hold["before"])
                hold["before"] = S.begin_change()
                hold["shown"] = time.time()
        made, report = {"new": []}, None
        try:
            report = work(lambda jobs: intake.build(jobs, S.data_dir, embedder(), on_progress=progress,
                                                    cancel=cancel.is_set, on_course=preview))
        finally:
            made = S.end_change(hold["before"])
        shown = [b["id"] for b in report["built"] if b["added"] or b["changed"]]
        hidden = set(shelf.load(S.data_dir, "hidden_courses.json", []))
        back = [c for c in shown if c in hidden]
        if back:                                # new notes in a hidden course bring it back
            shelf.save(S.data_dir, "hidden_courses.json", sorted(hidden - set(back)))
            S.reload()
        names = shelf.load(S.data_dir, "course_names.json", {})
        return {"news": news(S, report, made), "failed": report["failed"], "dropped": report["dropped"],
                "files_failed": report["files_failed"], "back": [names.get(c, c) for c in back],
                **(extra() if extra else {})}

    def start(kind: str, work):
        if not job.start(kind, work):
            return bad("Madad is still busy with the last change. Wait a moment.")
        return {"started": True}

    # -- adding --------------------------------------------------------------
    @app.get("/api/library")
    def lib():
        return {"places": library.usual_places(), "job": job.state,
                "result": job.result if job.state["status"] == "done" else None,
                "stars": S.meta["stars"]}

    @app.post("/api/library/pick")
    async def lib_pick(request: Request):
        if (await request.json()).get("files"):
            return {"paths": await run_in_threadpool(library.pick_files)}
        got = await run_in_threadpool(library.pick_folder)
        return {"path": got, "paths": [got] if got else []}

    def dropped(batch: str) -> str:
        if not re.fullmatch(r"[a-z0-9]{6,24}", batch):
            raise KeyError("bad batch")
        return os.path.join(S.data_dir, "added", batch, "Dropped files")

    @app.post("/api/library/drop")
    async def lib_drop(request: Request, batch: str, name: str):
        """One dragged-in file. The page cannot say where it came from, so
        Madad keeps a copy of it."""
        try:
            folder = dropped(batch)
        except KeyError:
            return bad("bad batch")
        parts = intake._sanitize_member(name)
        low = name.lower()
        if not parts or not (os.path.splitext(low)[1] in parsers.PARSERS or low.endswith(intake.ARCHIVE_EXT)):
            return {"kept": False}
        target = os.path.join(folder, *parts[-6:])
        os.makedirs(os.path.dirname(target), exist_ok=True)
        size = 0
        try:
            with open(target + ".part", "wb") as f:
                async for piece in request.stream():
                    size += len(piece)
                    if size > BIGGEST:
                        raise KeyError("too big")
                    f.write(piece)
            os.replace(target + ".part", target)
        except KeyError:
            os.remove(target + ".part")
            return bad(f"{parts[-1]} is too big.")
        return {"kept": True}

    def wanted(b: dict) -> list:
        if b.get("batch"):
            folder = dropped(str(b["batch"]))
            return [os.path.join(folder, n) for n in sorted(os.listdir(folder))] if os.path.isdir(folder) else []
        return [str(f) for f in b.get("folders") or b.get("paths") or []][:400]

    @app.post("/api/library/scan")
    async def lib_scan(request: Request):
        try:
            paths = wanted(await request.json())
        except KeyError:
            return bad("bad request")
        if not paths or any(not os.path.exists(p) for p in paths):
            return bad("That is not there any more." if paths else "Madad can't read those files.")

        def work(progress, cancel):
            found = intake.scan(paths, os.path.join(S.data_dir, "intake"), embedder(),
                                on_progress=progress, cancel=cancel.is_set)
            box["scan"] = shelf.plan(S.data_dir, found, embedder())
            return box["scan"]
        return start("scan", work)

    @app.post("/api/library/build")
    async def lib_build(request: Request):
        found = box["scan"]
        if job.state["kind"] != "scan" or job.state["status"] != "done" or not found:
            return bad("Choose a folder first.")
        # The page sends only choices; file paths come from our own scan.
        b = await request.json()
        jobs = shelf.choose(S.data_dir, found, list(b.get("courses") or []), list(b.get("unsorted") or []))
        if not jobs:
            return bad("Keep at least one course.")
        taken = {(bool(s.get("aside")), int(s["i"])) for s in b.get("unsorted") or [] if s.get("into")}

        def extra():
            shelf.seen(S.data_dir, found)
            for k in ("unsorted", "aside"):
                found[k] = [f for i, f in enumerate(found.get(k, [])) if (k == "aside", i) not in taken]
            return {"left": left(found)}
        return start("build", lambda progress, cancel: change(lambda go: go(jobs), progress, cancel, extra))

    @app.post("/api/library/add")
    async def lib_add(request: Request):
        """Files straight into a course the student named: nothing to confirm."""
        b = await request.json()
        into = str(b.get("into") or "")
        try:
            paths = wanted(b)
        except KeyError:
            return bad("bad request")
        if into not in shelf.registry(S.data_dir):
            return bad("That course is gone.")
        if not paths or any(not os.path.exists(p) for p in paths):
            return bad("That is not there any more." if paths else "Madad can't read those files.")

        def work(progress, cancel):
            found = intake.scan(paths, os.path.join(S.data_dir, "intake"), embedder(),
                                on_progress=progress, cancel=cancel.is_set)
            picked = {os.path.normcase(os.path.abspath(p)) for p in paths}
            mine = [x for x in found["aside"] if os.path.normcase(os.path.abspath(x["path"])) in picked]
            found["unsorted"] += [{k: v for k, v in x.items() if k != "reason"} for x in mine]
            found["aside"] = [x for x in found["aside"] if x not in mine]
            own = [x for x in found["personal"] if os.path.normcase(os.path.abspath(x["path"])) in picked]
            for x in own:                       # picked by hand, so it is wanted
                name = "/".join(x["name"].split("/")[-2:])
                found["unsorted"].append({"path": x["path"], "rel": name, "sha256": intake._sha256(x["path"]),
                                          "doc_type": "lecture", "state": "new", "home": ""})
            found["personal"] = [x for x in found["personal"] if x not in own]
            shelf.plan(S.data_dir, found)
            for f in found["unsorted"]:         # the last two folders are enough of a name
                f["rel"] = "/".join(f["rel"].replace("\\", "/").split("/")[-2:])
            jobs, elsewhere = shelf.into_one(S.data_dir, found, into)
            found["unsorted"] = []

            def extra():
                shelf.seen(S.data_dir, found)
                return {"left": left(found), "elsewhere": elsewhere}
            return change(lambda go: go(jobs), progress, cancel, extra)
        return start("add", work)

    @app.post("/api/library/reset")
    def lib_reset():
        if job.state["status"] != "running":
            job.state, job.result = {**job.state, "status": "idle", "kind": ""}, None
        return {"ok": True}

    @app.post("/api/library/cancel")
    def lib_cancel():
        job.cancel.set()
        return {"ok": True}

    # -- what changed on disk --------------------------------------------------
    @app.get("/api/library/check")
    async def lib_check():
        r = await run_in_threadpool(shelf.check, S.data_dir)
        if r["moved"]:                          # nothing to decide: just follow them
            await run_in_threadpool(shelf.settle_moved, S.data_dir, r["moved"])
        return r

    @app.post("/api/library/refresh")
    async def lib_refresh():
        """Read the new versions of files that were edited."""
        rows = (await run_in_threadpool(shelf.check, S.data_dir))["changed"]
        if not rows:
            return bad("Nothing has changed.")
        jobs: dict = {}
        names = shelf.load(S.data_dir, "course_names.json", {})
        for r in rows:
            jobs.setdefault(r["course"], []).append(
                {"sha256": await run_in_threadpool(intake._sha256, r["path"]), "rel": r["rel"], "path": r["path"]})
        todo = [{"id": c, "name": names.get(c, c), "files": fs, "cache_dir": shelf._cache(S.data_dir)}
                for c, fs in jobs.items()]
        return start("build", lambda progress, cancel: change(lambda go: go(todo), progress, cancel))

    @app.post("/api/library/find")
    async def lib_find(request: Request):
        """Files that moved: look for them in a folder the student points at."""
        folder = str((await request.json()).get("folder") or "")
        if not os.path.isdir(folder):
            return bad("That folder is not there any more.")
        return start("find", lambda progress, cancel: {
            "found": shelf.relocate(S.data_dir, folder, cancel, progress)})

    # -- arranging --------------------------------------------------------------
    @app.get("/api/shelf")
    def shelf_all():
        return shelf.overview(S.data_dir, S.meta)

    @app.get("/api/shelf/{cid}")
    def shelf_one(cid: str):
        try:
            return shelf.course(S.data_dir, cid, S.meta, S.chunks, S.desk.data["read"])
        except KeyError as e:
            return bad(e.args[0], 404)

    def visible() -> set:
        return set(shelf.registry(S.data_dir)) - galaxy.skipped(S.data_dir)

    def hide(b, on: bool):
        cids = {str(c) for c in b["ids"]} & set(shelf.registry(S.data_dir))
        if on and not visible() - cids:
            raise KeyError("Keep at least one course.")
        now = set(shelf.load(S.data_dir, "hidden_courses.json", []))
        shelf.save(S.data_dir, "hidden_courses.json", sorted(now | cids if on else now - cids))
        S.reload()
        return {"ok": True}

    def rename(b):
        cid, name = str(b["id"]), str(b.get("name") or "").strip()[:60]
        if cid not in shelf.registry(S.data_dir) or not name:
            raise KeyError("A course needs a name.")
        S.rename_course(cid, name)
        return {"ok": True}

    def term(b):
        text = shelf.set_term(S.data_dir, [str(c) for c in b.get("ids") or [b["id"]]], str(b.get("term") or ""))
        if galaxy.by_term(S.data_dir):
            galaxy.arrange(S.data_dir)
            S.reload()
        return {"term": text}

    def now(b):
        shelf.save(S.data_dir, shelf.NOW, {"term": str(b.get("term") or "")[:30]})
        return {"ok": True}

    def arrange(b):
        """Put the courses of each semester side by side in the sky."""
        galaxy.arrange(S.data_dir, start=True)
        S.reload()
        return {"ok": True}

    quick = {"hide": lambda b: hide(b, True), "show": lambda b: hide(b, False), "rename": rename, "term": term,
             "now": now, "arrange": arrange,
             "forgive": lambda b: shelf.save(S.data_dir, shelf.NOTE, {}) or {"ok": True}}
    rels = lambda b: [str(r) for r in b["rels"]]
    slow = {"remove": lambda b: shelf.without(S.data_dir, str(b["id"]), rels(b)),
            "move": lambda b: shelf.move(S.data_dir, str(b["id"]), rels(b), str(b.get("to") or ""),
                                         str(b.get("name") or "")),
            "join": lambda b: shelf.join(S.data_dir, str(b["id"]), str(b["to"])),
            "delete": lambda b: [{"id": str(b["id"]), "exact": True, "files": []}]}

    @app.post("/api/shelf/{action}")
    async def shelf_do(action: str, request: Request):
        if job.state["status"] == "running":
            return bad("Madad is still busy with the last change. Wait a moment.")
        try:
            b = await request.json()
            if action in quick:
                return await run_in_threadpool(quick[action], b)
            if action not in slow:
                return bad("no such action", 404)
            if b.get("id") not in shelf.registry(S.data_dir):
                raise KeyError("That course is gone.")
            jobs = await run_in_threadpool(slow[action], b)
        except (KeyError, ValueError, TypeError) as e:
            return bad(str(e.args[0]) if e.args else "bad request")
        return start("change", lambda progress, cancel: change(lambda go: go(jobs), progress, cancel))
