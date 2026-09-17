"""Course-overlap report: which topics do two courses share?

Uses each course's topic centroids from topics.json (contract §5): cosine
similarity between centroids of different courses surfaces shared ground
(e.g. DBS "keys" vs OOP "abstraction" rarely, but two DB courses heavily).
Pure Brain-side read-only analysis — the Engine is not involved.
"""

from __future__ import annotations

import math
import os

from .interface_files import InterfaceFileError, read_json_family


class CompareError(Exception):
    pass


def _load_topics(course: str, data_dir: str) -> dict:
    path = os.path.join(data_dir, "courses", course, "topics.json")
    try:
        _, payload = read_json_family(path, "topics")
    except InterfaceFileError as e:
        raise CompareError(f"{course}: {e}") from e
    import json
    doc = json.loads(payload.decode("utf-8"))
    return doc.get("centroids", {})


def _cosine(a: list, b: list) -> float:
    if len(a) != len(b):
        return 0.0  # different embedding spaces are incomparable
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def compare_courses(course_a: str, course_b: str, data_dir: str = "data",
                    top_n: int = 10) -> dict:
    """Cross-course topic pairs ranked by centroid cosine."""
    topics_a = _load_topics(course_a, data_dir)
    topics_b = _load_topics(course_b, data_dir)
    dims_ok = True
    any_vec = next(iter(topics_a.values()), None)
    if any_vec is not None:
        first_dim = len(any_vec)
        dims_ok = all(len(v) == first_dim for v in topics_a.values()) and \
            all(len(v) == first_dim for v in topics_b.values())
    if not dims_ok:
        raise CompareError(
            f"{course_a} and {course_b} have inconsistent embedding "
            "dimensions — re-ingest with the same embedding model")

    pairs = []
    for ta, va in topics_a.items():
        for tb, vb in topics_b.items():
            pairs.append({"a": ta, "b": tb, "score": _cosine(va, vb)})
    pairs.sort(key=lambda p: -p["score"])
    return {"course_a": course_a, "course_b": course_b,
            "pairs": pairs[:top_n]}


def format_comparison(report: dict) -> str:
    lines = [f"Topic overlap: {report['course_a']} × {report['course_b']}",
             "(centroid cosine; high = same ground is covered in both)"]
    for p in report["pairs"]:
        bar = "#" * int(round(p["score"] * 40))
        lines.append(f"  {p['a']:<22} ~ {p['b']:<22} {p['score']:.3f} {bar}")
    return "\n".join(lines)
