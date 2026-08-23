"""Elo-based adaptive practice (F-adapt).

After Pelánek et al., "Elo-based Learner Modeling for the Adaptive Practice
of Facts" (UMUAI 2017) and Klinkenberg, Straatemeier & van der Maas
(Computers & Education 2011): answering a card is a match between the
student (ability θ) and the item (difficulty d),

    P(correct) = 1 / (1 + exp(-(θ - d)))

and both ratings update after every answer with the classic Elo delta:

    θ ← θ + K·(outcome − P)          d ← d + K·(P − outcome)

Item selection targets a success rate of ~0.75 — the Maths Garden finding:
challenging but not discouraging. Ratings persist per course in the personal
store; everything is from scratch and offline.
"""

from __future__ import annotations

import json
import math
import os


class EloError(Exception):
    pass


K_ABILITY = 0.30       # single-user: ability moves briskly
K_ITEM = 0.15          # item difficulties stabilize faster
INITIAL_ABILITY = 0.0
INITIAL_DIFFICULTY = 0.0
TARGET_SUCCESS = 0.75  # Maths Garden's motivating sweet spot


def expected_correct(ability: float, difficulty: float) -> float:
    """Logistic win probability for student-vs-item."""
    z = max(-30.0, min(30.0, ability - difficulty))
    return 1.0 / (1.0 + math.exp(-z))


def load(course: str, data_dir: str = "data") -> dict:
    path = _store_path(data_dir, course)
    if not os.path.exists(path):
        return {"ability": INITIAL_ABILITY, "items": {}}
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except ValueError:
        raise EloError(f"{path}: corrupt Elo store") from None
    doc.setdefault("ability", INITIAL_ABILITY)
    doc.setdefault("items", {})
    return doc


def save(model: dict, course: str, data_dir: str = "data") -> str:
    path = _store_path(data_dir, course)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False)
    os.replace(tmp, path)
    return path


def record_answer(model: dict, item_key: str, correct: bool,
                  k_ability: float = K_ABILITY,
                  k_item: float = K_ITEM) -> float:
    """Update ability + item difficulty in place; returns P(correct) seen
    BEFORE the update (the honest prediction)."""
    items = model.setdefault("items", {})
    difficulty = items.get(item_key, INITIAL_DIFFICULTY)
    p = expected_correct(model["ability"], difficulty)
    outcome = 1.0 if correct else 0.0
    model["ability"] += k_ability * (outcome - p)
    items[item_key] = difficulty + k_item * (p - outcome)
    return p


def pick_next(candidates: list, model: dict,
              target_success: float = TARGET_SUCCESS):
    """The candidate whose current success probability lands closest to the
    target. `candidates` is a list of (item_key, payload); returns
    (item_key, payload, p)."""
    best = None
    for key, payload in candidates:
        difficulty = model["items"].get(key, INITIAL_DIFFICULTY)
        p = expected_correct(model["ability"], difficulty)
        if best is None or abs(p - target_success) < abs(best[2] - target_success):
            best = (key, payload, p)
    return best


def build_adaptive_queue(items: list, model: dict, length: int | None = None,
                         target_success: float = TARGET_SUCCESS) -> list:
    """Greedy adaptive ordering: repeatedly pick the not-yet-used item whose
    predicted success sits nearest the target, simulating that answering it
    was correct half the time when we have no real outcomes yet.

    `items` is a list of (item_key, payload). Difficulty drift during queue
    construction keeps the order from being monotone in one dimension; the
    real session re-rates after every true answer.
    """
    remaining = list(items)
    queue = []
    theta = model["ability"]
    while remaining and (length is None or len(queue) < length):
        best_i, best_key, best_payload, best_gap = 0, None, None, 1e9
        for i, (key, payload) in enumerate(remaining):
            d = model["items"].get(key, INITIAL_DIFFICULTY)
            p = expected_correct(theta, d)
            gap = abs(p - target_success)
            if gap < best_gap:
                best_i, best_key, best_payload, best_gap = i, key, payload, gap
        queue.append((best_key, best_payload))
        # Simulated mild success so consecutive picks vary in difficulty.
        d = model["items"].get(best_key, INITIAL_DIFFICULTY)
        theta += 0.5 * K_ABILITY * (1.0 - expected_correct(theta, d))
        remaining.pop(best_i)
    return queue


def _store_path(data_dir: str, course: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in course)
    return os.path.join(data_dir, "personal", f"elo_{safe}.json")
