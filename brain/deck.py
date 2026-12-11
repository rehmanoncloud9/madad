"""Flashcards, one memory each: what is due, what is new, edit, remove, undo.

The FSRS state of every card lives in data/personal/reviews_cards.json. Edits
and removals live in the desk's own file, so a rebuild never loses them.
"""

from __future__ import annotations

import hashlib
import time

from . import fsrs, memory

STORE = "cards"
NEW_A_DAY = 10
DAY = 86400.0


def key_of(card: dict) -> str:
    return hashlib.sha1(f"{card['course']}|{card['front'].lower()}".encode()).hexdigest()[:12]


def pick(cards: list, states: dict, now: float, n: int, new_left: int) -> list:
    """Cards to review now: the ones slipping away first, then a few new ones."""
    def left(st):
        return fsrs.retrievability((now - st["last_ts"]) / DAY, st["stability"])
    due = sorted((c for c in cards if c["key"] in states
                  and left(states[c["key"]]) < fsrs.DEFAULT_RETENTION),
                 key=lambda c: left(states[c["key"]]))
    fresh = [c for c in cards if c["key"] not in states][:max(0, new_left)]
    return (due + fresh)[:n]


class Deck:
    def __init__(self, studio):
        self.s = studio
        self._last = None

    def cards(self, course: str | None = None) -> list:
        d = self.s.desk.data
        hidden, edits = set(d["hidden_cards"]), d["edited_cards"]
        out, seen = [], set()
        for k, cards in self.s.cards.items():
            for c in cards:
                key = key_of(c)
                if key in hidden or key in seen or course and c["course"] != course:
                    continue
                seen.add(key)
                out.append({**c, **edits.get(key, {}), "key": key, "topic": k,
                            "own": str(c["id"]).startswith("own-")})
        return out

    def _states(self) -> dict:
        return fsrs.load_states(STORE, self.s.data_dir)

    def counts(self, course: str | None = None, now: float | None = None) -> dict:
        now, states, cards = now or time.time(), self._states(), self.cards(course)
        due = len(pick(cards, states, now, 10 ** 6, 0))
        return {"due": due, "new": sum(c["key"] not in states for c in cards), "all": len(cards),
                "new_today": self._new_left(states, now)}

    @staticmethod
    def _new_left(states: dict, now: float) -> int:
        day = time.strftime("%Y%m%d", time.localtime(now))
        met = sum(time.strftime("%Y%m%d", time.localtime(s.get("first", 0))) == day
                  for s in states.values())
        return max(0, NEW_A_DAY - met)

    def queue(self, course: str | None = None, n: int = 20, now: float | None = None) -> dict:
        now, states = now or time.time(), self._states()
        cards = self.cards(course)
        mem = {m["id"]: m for m in self.s.memory(False)}
        # New cards: the student's own, then topics already begun, taking topics in turn.
        turn: dict = {}
        for c in cards:
            c["_n"] = turn[c["topic"]] = turn.get(c["topic"], -1) + 1
        cards.sort(key=lambda c: (not c["own"], not mem[c["topic"]]["reps"], c.pop("_n")))
        out = []
        for c in pick(cards, states, now, n, self._new_left(states, now)):
            st = states.get(c["key"])
            wait = [fsrs.review(st, g, now_ts=now, last_ts=st["last_ts"] if st else None)
                    ["interval_days"] for g in (1, 2, 3, 4)]
            out.append({**c, "new": st is None, "wait": [0, *wait[1:]],
                        "name": self.s.meta["constellations"][c["topic"]]["name"]})
        return {"cards": out, **self.counts(course, now)}

    def _find(self, key: str) -> dict:
        for c in self.cards():
            if c["key"] == key:
                return c
        raise KeyError("That card is gone.")

    def grade(self, key: str, grade: int, now: float | None = None) -> dict:
        if not 1 <= grade <= 4:
            raise KeyError("bad grade")
        now, card, desk = now or time.time(), self._find(key), self.s.desk
        with desk._lock:
            states = self._states()
            prior = states.get(key)
            new = fsrs.review(prior, grade, now_ts=now, last_ts=prior["last_ts"] if prior else None)
            states[key] = {**new, "last_ts": now, "first": (prior or {}).get("first", now)}
            fsrs.save_states(STORE, states, self.s.data_dir)
            topic = memory.key_of(self.s.meta["constellations"][card["topic"]])
            before = fsrs.load_states(memory.STORE, self.s.data_dir).get(topic)
            mem = self.s.review(card["topic"], grade, False)
            self._last = (key, prior, topic, before)
        return {"memory": mem, "days": new["interval_days"]}

    def undo(self) -> dict:
        if self._last is None:
            raise KeyError("Nothing to undo.")
        key, prior, topic, before = self._last
        with self.s.desk._lock:
            for store, k, old in ((STORE, key, prior), (memory.STORE, topic, before)):
                states = fsrs.load_states(store, self.s.data_dir)
                if old is None:
                    states.pop(k, None)
                else:
                    states[k] = old
                fsrs.save_states(store, states, self.s.data_dir)
            self._last = None
        return {"ok": True}

    def edit(self, key: str, front: str, back: str) -> dict:
        front, back = " ".join(front.split())[:160], " ".join(back.split())[:600]
        if not front or not back:
            raise KeyError("A card needs both sides.")
        self._find(key)
        desk = self.s.desk
        with desk._lock:
            desk.data["edited_cards"][key] = {"front": front, "back": back}
            desk._save()
        return {"ok": True}

    def remove(self, key: str) -> dict:
        self._find(key)
        desk = self.s.desk
        with desk._lock:
            desk.data["hidden_cards"].append(key)
            desk._save()
        return {"ok": True}

    def restore(self, key: str) -> dict:
        desk = self.s.desk
        with desk._lock:
            if key in desk.data["hidden_cards"]:
                desk.data["hidden_cards"].remove(key)
                desk._save()
        return {"ok": True}

    def new(self, course: str, front: str, back: str) -> dict:
        """A card of the student's own, kept with the passage nearest to it."""
        if course not in self.s.chunks:
            raise KeyError("Choose a course for this card.")
        hits = self.s.search(f"{front} {back}"[:400], course)["results"]
        star = hits[0]["star"] if hits else next(
            c["offset"] for c in self.s.meta["courses"] if c["id"] == course)
        return self.s.desk.card(star, front, back)
