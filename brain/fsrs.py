"""FSRS — Free Spaced Repetition Scheduler, DSR memory model (F-sched).

After Jarrett Ye's FSRS ("Free Spaced Repetition Scheduling Algorithm",
open-spaced-repetition, 2021; DSR lineage: Three-Component Memory Model;
power forgetting curve adopted in FSRS v4.5, Anki's default since 23.10):

    R(t, S) = (1 + F * t/S) ** DECAY        F = 19/81, DECAY = -0.5

so retrievability is exactly 90% when t equals stability S. Each card
carries Difficulty (1..10), Stability (days), and we schedule intervals so
predicted recall at review time lands on `target_retention`.

Stability growth rewards *desirable difficulty*: reviewing at low
retrievability yields the largest gains; failures follow a separate
post-lapse stability formula. Weights are the published FSRS-4.5 defaults
(training on your own logs is future work — the interface already stores
everything needed).
"""

from __future__ import annotations

import json
import math
import os
import time

DECAY = -0.5
FACTOR = 19.0 / 81.0          # R(S, S) = 0.9 by construction
DEFAULT_RETENTION = 0.90

# Published FSRS-4.5 default weights (open-spaced-repetition/py-fsrs).
WEIGHTS = (
    0.4872, 1.4003, 3.7145, 13.8206, 5.1618, 1.2298, 0.8975,
    0.031, 1.6474, 0.1367, 1.0461, 2.1072, 0.0793, 0.3246,
    1.587, 0.2272, 2.8755,
)

# Practice outcomes map onto FSRS grades: 1 Again, 2 Hard, 3 Good, 4 Easy.
GRADE_AGAIN, GRADE_HARD, GRADE_GOOD, GRADE_EASY = 1, 2, 3, 4


class FSRSError(Exception):
    pass


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def retrievability(elapsed_days: float, stability: float) -> float:
    """Current recall probability along the power forgetting curve."""
    if stability <= 0:
        return 0.0
    t = max(0.0, elapsed_days)
    return _clamp((1.0 + FACTOR * t / stability) ** DECAY, 0.0, 1.0)


def interval_for(stability: float, target_retention: float = DEFAULT_RETENTION) -> int:
    """Days until retrievability decays to `target_retention`."""
    if stability <= 0:
        return 1
    days = (stability / FACTOR) * (target_retention ** (1.0 / DECAY) - 1.0)
    return max(1, int(round(days)))


def initial_difficulty(grade: int) -> float:
    return _clamp(WEIGHTS[4] - (grade - 3) * WEIGHTS[5], 1.0, 10.0)


def initial_stability(grade: int) -> float:
    if not 1 <= grade <= 4:
        raise FSRSError(f"grade must be 1..4, got {grade}")
    return max(0.1, WEIGHTS[grade - 1])


def next_difficulty(difficulty: float, grade: int) -> float:
    """Linear update with mean reversion toward the Good-grade anchor."""
    drifted = difficulty - WEIGHTS[6] * (grade - 3)
    reverted = WEIGHTS[7] * initial_difficulty(4) + (1.0 - WEIGHTS[7]) * drifted
    return _clamp(reverted, 1.0, 10.0)


def _post_lapse_stability(difficulty: float, stability: float,
                          retrievability_at_review: float) -> float:
    # Published FSRS-4.5 form: w11 * D^-w12 * ((S+1)^w13 - 1) * e^(w14(1-R)).
    # Forgetting never makes a memory MORE durable, hence the cap at S.
    fresh = (WEIGHTS[11]
             * (difficulty ** -WEIGHTS[12])
             * ((stability + 1.0) ** WEIGHTS[13] - 1.0)
             * math.exp(WEIGHTS[14] * (1.0 - retrievability_at_review)))
    return max(0.1, min(fresh, stability))


def _recall_stability(difficulty: float, stability: float,
                      retrievability_at_review: float, grade: int) -> float:
    bonus = WEIGHTS[16] if grade == GRADE_EASY else 1.0
    penalty = WEIGHTS[15] if grade == GRADE_HARD else 1.0
    growth = (1.0
              + math.exp(WEIGHTS[8])
              * (11.0 - difficulty)
              * (stability ** (-WEIGHTS[9]))
              * (math.exp(WEIGHTS[10] * (1.0 - retrievability_at_review)) - 1.0)
              * bonus * penalty)
    # Growth is always > 1 for valid inputs; guard degenerate floats anyway.
    return max(stability * 1.01, stability * growth)


def review(state: dict | None, grade: int, now_ts: float | None = None,
           last_ts: float | None = None,
           target_retention: float = DEFAULT_RETENTION) -> dict:
    """One review step. `state` is None for a first encounter. Returns the
    new {stability, difficulty, due_ts, reps, lapses} plus the interval."""
    now = now_ts if now_ts is not None else time.time()
    if state is None or not state.get("stability"):
        stability = initial_stability(grade)
        difficulty = initial_difficulty(grade)
    else:
        stability = float(state["stability"])
        difficulty = float(state["difficulty"])
        elapsed_days = 0.0 if last_ts is None else max(
            0.0, (now - float(last_ts)) / 86400.0)
        r = retrievability(elapsed_days, stability)
        if grade == GRADE_AGAIN:
            stability = _post_lapse_stability(difficulty, stability, r)
        else:
            stability = _recall_stability(difficulty, stability, r, grade)
        difficulty = next_difficulty(difficulty, grade)

    interval = interval_for(stability, target_retention)
    return {
        "stability": round(stability, 4),
        "difficulty": round(difficulty, 4),
        "interval_days": interval,
        "due_ts": now + interval * 86400.0,
        "reps": (int(state.get("reps", 0)) if state else 0) + 1,
        "lapses": ((int(state.get("lapses", 0)) if state else 0)
                   + (1 if grade == GRADE_AGAIN else 0)),
    }


def grade_from_outcome(correct: bool, self_rating: str = "") -> int:
    """Map a practice outcome (+optional 'hard'/'easy' self-rating) to a
    FSRS grade."""
    base = GRADE_GOOD if correct else GRADE_AGAIN
    rating = (self_rating or "").strip().lower()
    if rating.startswith("h"):
        return max(GRADE_AGAIN, base - 1)
    if rating.startswith("e"):
        return min(GRADE_EASY, base + 1)
    return base


# ---------------------------------------------------------------------------
# Per-course review-log store (personal data, stays on this machine)
# ---------------------------------------------------------------------------

def store_path(data_dir: str, course: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in course)
    return os.path.join(data_dir, "personal", f"reviews_{safe}.json")


def load_states(course: str, data_dir: str = "data") -> dict:
    path = store_path(data_dir, course)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        return doc.get("states", {}) if isinstance(doc, dict) else {}
    except ValueError:
        raise FSRSError(f"{path}: corrupt review store") from None


def save_states(course: str, states: dict, data_dir: str = "data") -> str:
    path = store_path(data_dir, course)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"states": states}, f, ensure_ascii=False)
    os.replace(tmp, path)
    return path


def record_review(course: str, card_key: str, grade: int,
                  data_dir: str = "data", now_ts: float | None = None) -> dict:
    """Update one card's DSR state through the store (load→review→save)."""
    states = load_states(course, data_dir)
    prior = states.get(card_key)
    last_ts = prior.get("last_ts") if prior else None
    new_state = review(prior, grade, now_ts=now_ts, last_ts=last_ts)
    stamp = now_ts if now_ts is not None else time.time()
    new_state["last_ts"] = stamp
    states[card_key] = new_state
    save_states(course, states, data_dir)
    return new_state


def due_cards(card_keys: list, course: str, data_dir: str = "data",
              now_ts: float | None = None,
              target_retention: float = DEFAULT_RETENTION) -> list:
    """Card keys whose predicted recall has dropped below target (plus
    never-seen keys, which are always due). Ordered most-overdue first."""
    now = now_ts if now_ts is not None else time.time()
    states = load_states(course, data_dir)
    scored = []
    for key in card_keys:
        st = states.get(key)
        if st is None:
            scored.append((-1.0, key))  # new material first
            continue
        r = retrievability((now - st.get("last_ts", now)) / 86400.0,
                           st["stability"])
        if r < target_retention:
            scored.append((r, key))
    scored.sort(key=lambda rs: rs[0])  # lowest retrievability = most urgent
    return [key for _, key in scored]
