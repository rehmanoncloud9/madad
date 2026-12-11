"""Does Madad's plan help when the student does NOT forget the way FSRS says?

Students here forget by a different published model: ACT-R with spacing
(Pavlik and Anderson, 2005). Madad never sees it, only right/wrong answers, so
it cannot win by grading its own homework. Every strategy gets exactly the
same number of reviews. Simulation, not a study of real students.

    python -m brain.prove_memory
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics as st

from . import fsrs, memory

A, C, TAU, NOISE, BETWEEN = 0.177, 0.217, -0.704, 0.255, 0.025
DAY = 86400.0
EXPOSURES = 4        # one 8-minute review rereads and recalls a topic several times


class ActR:
    """One topic in one simulated student's head."""

    def __init__(self, ease: float):
        self.ease, self.seen = ease, []          # [(time, decay)]

    def activation(self, t: float) -> float:
        total = 0.0
        for at, d in self.seen:
            gap = max(1.0, (t - at) * (BETWEEN if t - at > 3600 else 1.0))
            total += gap ** -d
        return math.log(total) + self.ease if total else -9.0

    def p(self, t: float) -> float:
        return 1 / (1 + math.exp((TAU - self.activation(t)) / NOISE))

    def study(self, t: float) -> None:
        m = self.activation(t)
        self.seen.append((t, A if m <= -9 else C * math.exp(min(m, 3)) + A))


class Strategy:
    def __init__(self, n, days, cap, rng):
        self.n, self.days, self.cap, self.rng = n, days, cap, rng
        self.begin()

    def begin(self):
        pass

    def saw(self, i, day, ok):
        pass


class Random(Strategy):
    def pick(self, day):
        return self.rng.sample(range(self.n), min(self.cap, self.n))


class InOrder(Strategy):
    def pick(self, day):
        return [(day * self.cap + j) % self.n for j in range(self.cap)]


class Cram(Strategy):
    """Nothing until the last three days, then the whole budget at once. Often
    more hours a day than a person has; CramHuman caps it at twice the usual."""

    def pick(self, day):
        left = min(3, self.days)
        k = day - (self.days - left)
        if k < 0:
            return []
        per = self.cap * self.days // left
        return [(k * per + j) % self.n for j in range(per)]


class CramHuman(Strategy):
    def pick(self, day):
        k = day - (self.days - min(3, self.days))
        return [] if k < 0 else [(k * 2 * self.cap + j) % self.n
                                 for j in range(2 * self.cap)]


class Leitner(Strategy):
    def begin(self):
        self.box, self.due = [0] * self.n, [0] * self.n

    def pick(self, day):
        order = sorted(range(self.n), key=lambda i: (self.due[i] > day, self.due[i],
                                                     self.box[i], i))
        return order[:self.cap]

    def saw(self, i, day, ok):
        self.box[i] = min(4, self.box[i] + 1) if ok else 0
        self.due[i] = day + [1, 2, 4, 8, 16][self.box[i]]


class SM2(Strategy):
    """SuperMemo 2, the algorithm Anki used by default for years."""

    def begin(self):
        self.ef, self.rep = [2.5] * self.n, [0] * self.n
        self.ivl, self.due = [0.0] * self.n, [0.0] * self.n

    def pick(self, day):
        return sorted(range(self.n), key=lambda i: (self.due[i] > day, self.due[i], i))[:self.cap]

    def saw(self, i, day, ok):
        q = 4 if ok else 2
        if ok:
            self.rep[i] += 1
            self.ivl[i] = {1: 1, 2: 6}.get(self.rep[i], self.ivl[i] * self.ef[i])
        else:
            self.rep[i], self.ivl[i] = 0, 1
        self.ef[i] = max(1.3, self.ef[i] + 0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
        self.due[i] = day + self.ivl[i]


class Madad(Strategy):
    """The shipped planner, replanned every morning from the answers so far."""

    def begin(self):
        self.cons = [{"id": i, "course": "X", "name": str(i), "size": 100}
                     for i in range(self.n)]
        self.state, self.last = {}, {}

    def pick(self, day):
        mem = [{"id": i, "s": self.state[i]["stability"], "d": self.state[i]["difficulty"],
                "age": day - self.last[i], "reps": self.state[i]["reps"]}
               if i in self.state else {"id": i, "s": 0.0, "age": 0.0, "d": 5.0, "reps": 0}
               for i in range(self.n)]
        p = memory.plan(self.cons, mem, max(1, self.days - day),
                        self.cap * memory.MINUTES_PER_REVIEW)
        return p["schedule"][0]["items"]

    def saw(self, i, day, ok):
        self.state[i] = fsrs.review(self.state.get(i), 3 if ok else 1, now_ts=day * DAY,
                                    last_ts=self.last[i] * DAY if i in self.last else None)
        self.last[i] = day


ALL = {"Random order": Random, "Course order": InOrder, "Cram, last 3 days": Cram,
       "Cram, twice the daily time": CramHuman,
       "Leitner boxes": Leitner, "SM-2 (old Anki)": SM2, "Madad": Madad}


def run(cls, n, days, cap, seed) -> float:
    rng = random.Random(seed)
    heads = [ActR(rng.gauss(0, 0.45)) for _ in range(n)]
    plan = cls(n, days, cap, random.Random(seed + 1))
    for day in range(days):
        for j, i in enumerate(plan.pick(day)):
            t = day * DAY + j * 60 + 1
            ok = rng.random() < heads[i].p(t)
            for k in range(EXPOSURES):
                heads[i].study(t + 20 * k)
            plan.saw(i, day, ok)
    return (st.mean(h.p(days * DAY) for h in heads),
            st.mean(h.p((days + 30) * DAY) for h in heads))


def main() -> None:
    out, seeds = {}, range(12)
    for days, cap, n in ((7, 6, 30), (14, 5, 40), (30, 6, 60), (60, 6, 80)):
        key = f"{n} topics, {days} days, {cap} reviews a day"
        rows = {}
        for name, cls in ALL.items():
            xs = [run(cls, n, days, cap, s) for s in seeds]
            rows[name] = {}
            for k, label in enumerate(("exam day", "a month later")):
                v = [x[k] for x in xs]
                rows[name][label] = {"recall": round(st.mean(v), 4),
                                     "ci95": round(1.96 * st.stdev(v) / len(v) ** 0.5, 4)}
            print("  ", name, {k: v["recall"] for k, v in rows[name].items()}, flush=True)
        out[key] = rows
        print(key, flush=True)
    os.makedirs("reports", exist_ok=True)
    with open("reports/memory_benchmark.json", "w", encoding="utf-8") as f:
        json.dump({"student_model": "ACT-R (Pavlik & Anderson 2005), not FSRS",
                   "simulated": True, "students": len(seeds), "results": out}, f, indent=1)


if __name__ == "__main__":
    main()
