"""Web routes for the notebook, deck, papers, reader and real slides. No logic."""

from __future__ import annotations

import os

from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response


def _ids(text: str) -> list:
    return [int(t) for t in text.split(",") if t.strip().isdigit()]


def add_routes(app, S) -> None:
    def get(url, work):
        """A GET that answers a missing thing with a sentence, not a crash."""
        async def handler(request: Request):
            try:
                return await run_in_threadpool(work, request)
            except (KeyError, ValueError) as e:
                return JSONResponse({"error": str(e.args[0]) if e.args else "not found"}, 404)
        app.add_api_route(url, handler, methods=["GET"], response_model=None)

    q = lambda r, k, d="": r.query_params.get(k, d)
    course = lambda r: q(r, "course") if q(r, "course") in S.chunks else ""
    get("/api/notebook", lambda r: S.notebook.everything(course(r)))
    get("/api/overview", lambda r: S.notebook.overview())
    get("/api/deadlines", lambda r: S.notebook.deadlines())
    get("/api/files", lambda r: S.notebook.files(course(r)))
    get("/api/reader/{star}", lambda r: S.notebook.reader(int(r.path_params["star"])))
    get("/api/revise", lambda r: S.notebook.revise(course(r), _ids(q(r, "topics"))))
    get("/api/deck", lambda r: S.deck.queue(course(r) or None))
    get("/api/cards", lambda r: S.deck.cards(course(r) or None))
    get("/api/papers", lambda r: {"mine": S.papers.list(), "files": S.papers.choices()})
    get("/api/paper/{pid}", lambda r: S.papers.get(r.path_params["pid"]))

    def download(url, name, kind, make):
        get(url, lambda r: Response(make(r), media_type=kind, headers={
            "Content-Disposition": f'attachment; filename="{name}"'}))
    download("/api/notebook.md", "madad-notebook.md", "text/markdown; charset=utf-8",
             lambda r: S.notebook.markdown(course(r)))
    download("/api/notebook.docx", "madad-notebook.docx",
             "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
             lambda r: S.notebook.word(course(r)))
    download("/api/calendar.ics", "madad-deadlines.ics", "text/calendar; charset=utf-8",
             lambda r: S.notebook.calendar())
    download("/api/backup.zip", "madad-backup.zip", "application/zip", lambda r: S.notebook.backup())

    def pages(r):
        source = S.source_path(int(r.path_params["star"]))
        if not source or not S.slides.can(source):
            raise KeyError("Madad can't show that file here.")
        state, pdf = S.slides.get(source)
        if q(r, "ask"):
            return {"state": state}
        if state != "ready":
            raise KeyError("Those slides are not ready yet.")
        return FileResponse(pdf, media_type="application/pdf", content_disposition_type="inline")
    get("/api/pages/{star}", pages)

    num = lambda b, k: None if b.get(k) is None else float(b[k])
    actions = {
        "note": lambda b: S.notebook.write(str(b["key"]), str(b.get("text") or "")),
        "unmark": lambda b: S.notebook.unmark(str(b["course"]), str(b["chunk"]), str(b["quote"])),
        "answer": lambda b: S.notebook.keep_answer(str(b["q"]), list(b["claims"])),
        "drop-answer": lambda b: S.notebook.drop_answer(str(b["id"])),
        "deadline": lambda b: S.notebook.add_deadline(str(b.get("title") or ""), str(b.get("date") or ""),
                                                      str(b.get("course") or "")),
        "deadline-done": lambda b: S.notebook.change_deadline(str(b["id"]), bool(b.get("done"))),
        "deadline-drop": lambda b: S.notebook.change_deadline(str(b["id"]), remove=True),
        "card-grade": lambda b: S.deck.grade(str(b["key"]), int(b["grade"])),
        "card-undo": lambda b: S.deck.undo(),
        "card-edit": lambda b: S.deck.edit(str(b["key"]), str(b["front"]), str(b["back"])),
        "card-drop": lambda b: S.deck.remove(str(b["key"])),
        "card-back": lambda b: S.deck.restore(str(b["key"])),
        "card-new": lambda b: S.deck.new(str(b.get("course")), str(b.get("front") or ""), str(b.get("back") or "")),
        "paper": lambda b: S.papers.start(b.get("star") if b.get("star") is None else int(b["star"]),
                                          str(b.get("text") or ""), str(b.get("course") or ""),
                                          int(b.get("minutes") or 0)),
        "paper-save": lambda b: S.papers.save(str(b["id"]), int(b["n"]), b.get("answer"), num(b, "mark")),
        "paper-finish": lambda b: S.papers.finish(str(b["id"])),
        "paper-drop": lambda b: S.papers.remove(str(b["id"])),
        "answer-key": lambda b: S.quiz.key([str(i) for i in b["ids"]]),
        "flag": lambda b: S.quiz.flag(str(b["id"])),
        "explain": lambda b: S.desk.explain(b.get("stop") or int(b["topic"]), str(b["term"]),
                                            str(b.get("text") or "")[:3000])}

    @app.post("/api/do/{action}")
    async def do(action: str, request: Request):
        if action not in actions:
            return JSONResponse({"error": "no such action"}, 404)
        try:
            return await run_in_threadpool(actions[action], await request.json())
        except (KeyError, ValueError, TypeError, IndexError) as e:
            return JSONResponse({"error": str(e.args[0]) if e.args else "bad request"}, 400)

    @app.post("/api/restore")
    async def restore(request: Request):
        if int(request.headers.get("content-length") or 0) > 60 * 1024 * 1024:
            return JSONResponse({"error": "That file is too big to be a Madad backup."}, 400)
        try:
            return await run_in_threadpool(S.notebook.restore, await request.body())
        except KeyError as e:
            return JSONResponse({"error": e.args[0]}, 400)
