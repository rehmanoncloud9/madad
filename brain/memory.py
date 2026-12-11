"""Memory of each constellation, as FSRS states, plus the exam rescue plan.

Real reviews live in data/personal/reviews_galaxy.json (the fsrs.py store).
`simulated()` is a clearly labelled stand-in learner for demonstrations: it is
produced by running the same FSRS model over an invented review history, and it
is never written to disk.

Everything numeric here is a model FORECAST, not a measured learning result.
"""

from __future__ import annotations

import random
import time

from . import fsrs

STORE = "galaxy"
DAY = 86400.0
MINUTES_PER_REVIEW = 8


def key_of(constellation: dict) -> str:
    """Stable across rebuilds that keep the same clustering."""
    return constellation.get("key") or f"{constellation['course']}/{constellation['name']}"


def real(constellations: list, data_dir: str = "data",
         now: float | None = None) -> list:
    now = now or time.time()
    states = fsrs.load_states(STORE, data_dir)
    out = []
    for c in constellations:
        st = states.get(key_of(c))
        out.append({"id": c["id"], "s": 0.0, "age": 0.0, "d": 5.0, "reps": 0}
                   if not st else
                   {"id": c["id"], "s": st["stability"], "d": st["difficulty"],
                    "age": max(0.0, (now - st["last_ts"]) / DAY),
                    "reps": st["reps"]})
    return out


def simulated(constellations: list, seed: int = 11) -> list:
    rng = random.Random(seed)
    out = []
    for c in constellations:
        if rng.random() < 0.14:                       # never opened
            out.append({"id": c["id"], "s": 0.0, "age": 0.0, "d": 5.0, "reps": 0})
            continue
        day, state, last = -rng.uniform(25, 75), None, None
        skill = rng.uniform(0.45, 0.95)
        for _ in range(rng.randint(1, 5)):
            grade = (fsrs.GRADE_GOOD if rng.random() < skill
                     else fsrs.GRADE_AGAIN)
            state = fsrs.review(state, grade, now_ts=day * DAY,
                                last_ts=None if last is None else last * DAY)
            last = day
            day += rng.uniform(2, 16)
            if day > -0.5:
                break
        out.append({"id": c["id"], "s": state["stability"],
                    "d": state["difficulty"], "age": -last,
                    "reps": state["reps"]})
    return out


def recall(m: dict, days_ahead: float = 0.0) -> float:
    return fsrs.retrievability(m["age"] + days_ahead, m["s"]) if m["s"] else 0.0


def _after_review(m: dict, day: float) -> dict:
    """The state if this constellation is reviewed successfully on `day`."""
    prior = {"stability": m["s"], "difficulty": m["d"]} if m["s"] else None
    st = fsrs.review(prior, fsrs.GRADE_GOOD, now_ts=day * DAY,
                     last_ts=-m["age"] * DAY if prior else None)
    # age is measured from day 0, so a review on `day` sits at age -day.
    return {**m, "s": st["stability"], "d": st["difficulty"], "age": -day,
            "reps": m["reps"] + 1}


def _average(mem: list, weight: dict, day: float) -> float:
    total = sum(weight[m["id"]] for m in mem) or 1.0
    return sum(weight[m["id"]] * recall(m, day) for m in mem) / total


def plan(constellations: list, mem: list, exam_days: int,
         minutes_per_day: int, course: str | None = None) -> dict:
    """Pick, for each day, the reviews that raise recall ON EXAM DAY the most.

    Compared with the same number of reviews spent two ordinary ways:
    reading in course order, and cramming everything into the last days.
    All three assume every review succeeds.
    """
    scope = [c for c in constellations if not course or c["course"] == course]
    by_id = {c["id"]: c for c in scope}
    mem = [m for m in mem if m["id"] in by_id]
    weight = {i: c["size"] ** 0.5 for i, c in by_id.items()}
    per_day = max(1, minutes_per_day // MINUTES_PER_REVIEW)
    exam_days = max(1, exam_days)

    state = {m["id"]: m for m in mem}
    schedule = []
    for day in range(exam_days):
        gains = []
        for i, m in state.items():
            after = _after_review(m, day)
            gains.append((weight[i] * (recall(after, exam_days)
                                       - recall(m, exam_days)), i))
        gains.sort(key=lambda g: (-g[0], g[1]))
        today = [i for g, i in gains[:per_day] if g > 1e-4]
        for i in today:
            state[i] = _after_review(state[i], day)
        schedule.append({"day": day, "items": today})

    def run(reviews: list) -> float:
        s = {m["id"]: m for m in mem}
        for day, i in reviews:
            s[i] = _after_review(s[i], day)
        return _average(list(s.values()), weight, exam_days)

    ids = [m["id"] for m in mem]
    slots = per_day * exam_days
    in_order = [(n // per_day, ids[n % len(ids)]) for n in range(slots)] if ids else []
    cram_days = max(1, min(3, exam_days))
    cram = [(exam_days - cram_days + n * cram_days // max(1, slots),
             ids[n % len(ids)]) for n in range(slots)] if ids else []
    return {"exam_days": exam_days, "per_day": per_day, "reviews": slots,
            "minutes_per_day": minutes_per_day, "schedule": schedule,
            "memory": list(state.values()),
            "recall": {"nothing": _average(mem, weight, exam_days),
                       "in_order": run(in_order), "cram": run(cram),
                       "madad": _average(list(state.values()), weight, exam_days),
                       "today": _average(mem, weight, 0)}}
