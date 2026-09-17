"""Saved searches (F-saved): name a query, re-run it in one step.

Stores full Engine request dicts (mode/course/k/query/fusion/...) under the
personal store. Running replays the EXACT stored request through
`engine_client.query_engine` — same protocol as everything else, no new
search machinery.
"""

from __future__ import annotations

import json
import os
import time


class SearchStoreError(Exception):
    pass


def _store_path(data_dir: str) -> str:
    return os.path.join(data_dir, "personal", "searches.json")


def _sanitize(name: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "-_." else "_"
                      for c in name.strip().lower())
    if not cleaned:
        raise SearchStoreError("search name is empty")
    return cleaned[:64]


def save_search(name: str, request: dict, data_dir: str = "data") -> dict:
    if not isinstance(request, dict) or not request.get("query_text"):
        raise SearchStoreError("request must include query_text")
    entry = {"request": request,
             "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    store = _load_store(data_dir)
    store[_sanitize(name)] = entry
    _write_store(store, data_dir)
    return {"name": _sanitize(name), **entry}


def get_search(name: str, data_dir: str = "data") -> dict:
    store = _load_store(data_dir)
    key = _sanitize(name)
    if key not in store:
        known = ", ".join(sorted(store)) or "none"
        raise SearchStoreError(f"no saved search '{key}' (saved: {known})")
    return {"name": key, **store[key]}


def list_searches(data_dir: str = "data") -> list[dict]:
    store = _load_store(data_dir)
    out = []
    for key in sorted(store):
        req = store[key].get("request", {})
        out.append({"name": key,
                    "course": req.get("course", ""),
                    "mode": req.get("mode", ""),
                    "query_text": req.get("query_text", ""),
                    "created": store[key].get("created", "")})
    return out


def delete_search(name: str, data_dir: str = "data") -> bool:
    store = _load_store(data_dir)
    key = _sanitize(name)
    if key not in store:
        return False
    del store[key]
    _write_store(store, data_dir)
    return True


def _load_store(data_dir: str) -> dict:
    path = _store_path(data_dir)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        try:
            doc = json.load(f)
        except ValueError as e:
            raise SearchStoreError(f"{path}: corrupt store: {e}") from None
    return doc if isinstance(doc, dict) else {}


def _write_store(store: dict, data_dir: str) -> None:
    path = _store_path(data_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(store, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
