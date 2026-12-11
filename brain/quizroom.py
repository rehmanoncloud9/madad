"""Quizzes by topic: picks questions, grades answers, keeps the score.

Three sources, all with an answer known before the question is asked: the
course glossary (concepts.py), blanks cut from the notes (cloze.py) and
computed problems (problems.py). A topic is one constellation of the sky, so
every answer also moves that topic's memory.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import zlib
from collections import Counter, OrderedDict

import numpy as np

from . import cloze, concepts, memory, problems, quizgen, topics

KEEP = 400
IDLE_SECONDS = 15
ABOUT = 3                  # raise to rebuild saved course vocabularies
BANK_GOAL = 12             # checked questions to have ready per topic
PATIENCE = 14.0            # seconds a student may wait for fresh questions
LOG = "quiz_log.jsonl"
# Skills whose first keyword is an everyday word ("mean", "binary") are
# recognised by words only that subject uses.
ANCHORS = {"descriptive_stats": ["standard deviation", "variance", "median"],
           "base_convert": ["hexadecimal", "base conversion", "number systems", "octal"],
           "stack_queue_trace": ["lifo", "fifo"],
           "integral_poly": ["definite integral", "antiderivative", "integrand"],
           "oop_static_trace": ["instance variable", "instance variables"],
           "rsa_encrypt": ["rsa", "public key"], "combinatorics": ["permutations", "binomial"],
           "det2": ["determinant", "determinants"], "det3": ["determinant", "cofactor"],
           "chain_rule": ["chain rule"], "product_rule": ["product rule"],
           "limit": ["one-sided limits", "limits", "indeterminate"]}


_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def pretty(t: str) -> str:
    """Plain-text maths the way a textbook prints it."""
    t = t.replace("->", "→")
    t = re.sub(r" [+-] \(0\)[a-z]+(\^\d+)?", "", t)
    t = re.sub(r"\(1\)(?=[a-z])", "", t)
    t = re.sub(r"\((\d+)\)(?=[a-z])", r"\1", t)
    t = re.sub(r"\+ \(-(\d+)\)", r"- \1", t)
    t = re.sub(r"- \(-(\d+)\)", r"+ \1", t)
    t = re.sub(r"(?<=[+\-] )\((\d+)\)", r"\1", t)
    t = re.sub(r"approaches \((-?\d+)\)", r"approaches \1", t)
    t = re.sub(r"\^\(?(-?\d+)\)?", lambda m: m[1].translate(_SUP), t)
    t = re.sub(r"\b1(?=[a-z][⁰¹²³⁴⁵⁶⁷⁸⁹ ])", "", t)
    return re.sub(r"(?<=[\w⁰¹²³⁴⁵⁶⁷⁸⁹])\*(?=[a-z])", "", t)


def problem(name: str, seed: int) -> dict:
    q = {**problems.make(name, seed), "seed": seed}
    if "class " in q["question"]:              # code must stay exactly as written
        return q
    nice = [pretty(o) for o in q["options"]]
    if len(set(nice)) < len(nice):
        return q
    return {**q, "question": pretty(q["question"]), "options": nice,
            "explanation": pretty(q["explanation"])}


def _on_battery() -> bool:
    if os.name != "nt":
        return False
    import ctypes
    state = (ctypes.c_byte * 12)()
    return bool(ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(state))) and state[0] == 0


class Bank:
    """Checked fill-the-blank questions of one course, saved as they pass."""

    def __init__(self, data_dir: str, course: str):
        self.path = os.path.join(data_dir, "quizbank", f"{course}.cloze.json")
        self.data = {"judged": {}, "items": {}}
        try:
            with open(self.path, encoding="utf-8") as f:
                self.data = json.load(f)
        except (OSError, ValueError):
            pass

    @property
    def items(self) -> dict:
        return self.data["items"]

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False)
        os.replace(tmp, self.path)


class QuizRoom:
    def __init__(self, studio):
        self.s = studio
        self.open: OrderedDict = OrderedDict()      # questions shown, by id
        self.last_used = 0.0
        self.closed = False                         # a reload replaced this room
        self._banks: dict = {}
        self._course: dict = {}                     # per-course vocabulary, lazily
        self._waiting: dict = {}                    # topic -> untried candidates
        self._fits: dict = {}                       # topic -> problem generators
        self._lock = threading.RLock()
        self._want: list = []                       # topics a student just asked for

    # -- what a course and a topic contain ---------------------------------
    def glossary(self, course: str) -> concepts.Glossary:
        return concepts.Glossary(self.s.data_dir, course)

    def bank(self, course: str) -> Bank:
        with self._lock:
            if course not in self._banks:
                self._banks[course] = Bank(self.s.data_dir, course)
            return self._banks[course]

    def topic_of(self, course: str, chunk_id) -> int | None:
        star = self.s.index.get((course, chunk_id))
        return None if star is None else int(self.s.star_c[star])

    def course_topics(self, course: str) -> list:
        return [k for k in self.s.meta["constellations"] if k["course"] == course]

    def passages(self, topic: int) -> list:
        """The topic's passages, in the notes' own order."""
        return self._about(self.s.meta["constellations"][topic]["course"])["rows"].get(topic, [])

    def _about(self, course: str) -> dict:
        with self._lock:
            if course in self._course:
                return self._course[course]
            chunks = self.s.chunks[course]
            at = [self.topic_of(course, c.chunk_id) for c in chunks]
            rows: dict = {}
            for c, k in zip(chunks, at):
                if k is not None:
                    rows.setdefault(k, []).append(c)
            # Reading a whole course for its vocabulary takes seconds, so keep it.
            path = os.path.join(self.s.data_dir, "quizbank", f"{course}.topics.json")
            sign = [ABOUT, len(chunks), zlib.crc32(np.asarray(at, np.int32).tobytes())]
            saved = {}
            try:
                with open(path, encoding="utf-8") as f:
                    saved = json.load(f)
            except (OSError, ValueError):
                pass
            if saved.get("sign") != sign:
                mine = topics.key_phrases([c.text for c in chunks], at, top=60)
                every = list(dict.fromkeys(p for ps in mine.values() for p in ps))
                things = cloze.nouns(every, [c.text for c in chunks])
                saved = {"sign": sign, "vocab": [p for p in every if p in things],
                         "mine": {str(k): [p for p in ps if p in things] for k, ps in mine.items()},
                         "fits": {str(k): v for k, v in self._fit(rows).items()}}
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path + ".tmp", "w", encoding="utf-8") as f:
                    json.dump(saved, f, ensure_ascii=False)
                os.replace(path + ".tmp", path)
            vocab = saved["vocab"]
            self._fits.update({int(k): v for k, v in saved["fits"].items()})
            about = {"rows": rows, "vocab": vocab,
                     "mine": {int(k): v for k, v in saved["mine"].items()},
                     "vectors": cloze.embed_terms(vocab, self.s.embed_many)}
            self._course[course] = about
            return about

    def generators(self, topic: int) -> list:
        """Exact-answer problems for this topic: those its course covers, in
        the topics where their own words are used most."""
        self._about(self.s.meta["constellations"][topic]["course"])
        return self._fits.get(topic, [])

    @staticmethod
    def _fit(rows: dict) -> dict:
        blob = {k: " ".join(c.text for c in cs).lower() for k, cs in rows.items()}
        whole = " ".join(blob.values())
        fits: dict = {k: [] for k in blob}
        for name in problems.match([whole.ljust(201)], None, k=14):
            if name.startswith("oop") and whole.count("instance variable") < 8:
                continue
            terms = ANCHORS.get(name) or problems.GENERATORS[name]["terms"]
            share = {}
            for k, t in blob.items():
                # The first terms name the skill; the rest only support it.
                hits = [problems.count_word(t, x) for x in terms[:4]]
                # About once in 1,400 words: a subject here, not a stray word.
                if sum(hits[:2]) >= max(4, 0.7 * t.count(" ") / 1000):
                    share[k] = (3 * hits[0] + sum(hits[1:])) / max(400, len(t)) ** 0.5
            top = max(share.values(), default=0)
            for k, v in share.items():
                if v >= 0.5 * top:
                    fits[k].append(name)
        return fits

    def _candidates(self, topic: int) -> list:
        with self._lock:
            if topic not in self._waiting:
                course = self.s.meta["constellations"][topic]["course"]
                about, bank = self._about(course), self.bank(course)
                rows = [(c.text, c) for c in about["rows"].get(topic, [])]
                out = []
                for sentence, term, chunk in cloze.candidates(
                        rows, about["mine"].get(topic, []), 80):
                    wrong = cloze.wrong_options(sentence, term, about["vocab"], about["vectors"])
                    if len(wrong) == 3:
                        q = cloze.make(sentence, term, wrong, chunk)
                        if cloze.fair(q) and q["id"] not in bank.data["judged"]:
                            out.append(q)
                self._waiting[topic] = out
            return self._waiting[topic]

    def check_one(self, topic: int) -> bool | None:
        """Examine the topic's next candidate. None: there are none left."""
        waiting = self._candidates(topic)
        with self._lock:
            if not waiting:
                return None
            q = waiting.pop(0)
        course = self.s.meta["constellations"][topic]["course"]
        name, bank = self.s.course_name(course), self.bank(course)
        score = cloze.worth_asking(q["evidence"], self.s.slm, name)
        if score >= cloze.WORTH:
            score = cloze.solvable(q, self.s.slm, name)
            ok = score >= cloze.SOLVED
        else:
            ok = False
        with self._lock:
            bank.data["judged"][q["id"]] = round(score, 3)
            if ok:
                bank.items[q["id"]] = q
            bank.save()
        return ok

    def ready(self, topic: int) -> list:
        """Checked questions for one topic, right now."""
        course = self.s.meta["constellations"][topic]["course"]
        return [q for q in list(self.bank(course).items.values())
                if cloze.fair(q) and self.topic_of(course, q["passage_id"]) == topic]

    def prepare(self, wanted: list, goal: int, patience: float = PATIENCE) -> None:
        """Check questions for these topics while the student waits, briefly."""
        with self._lock:
            self._want = list(dict.fromkeys(wanted + self._want))[:12]
        end, live = time.time() + patience, list(wanted)
        while not self.s.slm.ready() and self.s.slm.available() and time.time() < end:
            time.sleep(0.2)                    # still loading after the app opened
        if not self.s.slm.ready():
            return
        have = sum(len(self.ready(k)) for k in wanted)
        while live and have < goal and time.time() < end:
            for k in list(live):
                got = self.check_one(k)
                if got is None:
                    live.remove(k)
                have += bool(got)
                if have >= goal or time.time() >= end:
                    break

    # -- a quiz ------------------------------------------------------------
    def _pool(self, topic: int, n: int, rng: random.Random, seen: Counter, defined: dict,
              near: set = frozenset()) -> list:
        """Up to n questions on one topic: sources take turns, least-seen first."""
        course = self.s.meta["constellations"][topic]["course"]
        blanks = self.ready(topic)
        rng.shuffle(blanks)
        first = lambda q: (bool(near) and q["passage_id"] not in near, seen[q["id"]])
        blanks.sort(key=first)
        bad = set(self.s.desk.data["flagged"])
        names = [x for x in self.generators(topic)
                 if f"{x}@{memory.key_of(self.s.meta['constellations'][topic])}" not in bad]
        blanks = [q for q in blanks if q["id"][:-1] not in bad]
        rng.shuffle(names)
        worked, said = [], set()
        for i in range(n * 2 if names else 0):
            q = problem(names[i % len(names)], rng.randrange(10 ** 6))
            if q["question"] not in said and len(worked) < n:
                said.add(q["question"])
                worked.append(q)
        meant = sorted((q for q in defined.get(topic, []) if q["id"][:-1] not in bad), key=first)
        out, queues = [], [list(blanks), worked, list(meant)]
        if not any(queues):
            # No model to check with yet: the note's own words, and said so.
            queues[0] = [{**q, "unchecked": True} for q in self._candidates(topic)[:n]]
        # One idea is asked once, however many sentences mention it.
        asked: set = set()
        while len(out) < n and any(queues):
            for queue in queues:
                while queue and len(out) < n:
                    q = queue.pop(0)
                    idea = str(q["options"][q["answer"]]).lower() if q["kind"] != "computed" else q["id"]
                    if idea in asked:
                        continue
                    asked.add(idea)
                    out.append({**q, "course": course, "topic": topic})
                    break
        return out

    def choose(self, course: str | None, n: int, chosen: list | None = None,
               only_mistakes: bool = False, patience: float = PATIENCE,
               near: set | None = None) -> list:
        self.last_used = time.time()
        rng = random.Random()
        if only_mistakes:
            bad = set(self.s.desk.data["flagged"])
            return self._show([q for q in self.mistakes(course, n + len(bad)) if q["id"][:-1] not in bad][:n])
        cons = self.s.meta["constellations"]
        wanted = [k for k in (chosen or []) if 0 <= k < len(cons)]
        if not wanted:
            pick = [k["id"] for k in cons if not course or k["course"] == course]
            # Nothing chosen: lead with the topics closest to being forgotten.
            mem = {m["id"]: memory.recall(m) for m in self.s.memory(False)}
            rng.shuffle(pick)
            pick.sort(key=lambda k: (mem[k] == 0, mem[k]))
            wanted = pick[:max(4, n // 2)] if course else self._spread(pick, max(5, n // 2))
        near = near or set()
        for k in wanted if near else []:     # these pages' questions are checked first
            waiting = self._candidates(k)
            with self._lock:
                waiting.sort(key=lambda q: q["passage_id"] not in near)
        self.prepare(wanted, n, patience)
        seen = Counter(r["id"] for r in self.log())
        defined: dict = {}
        for cid in {cons[k]["course"] for k in wanted}:
            entries = self.glossary(cid).entries
            by_chunk = {e["chunk"]: self.topic_of(cid, e["chunk"]) for e in entries}
            for q in concepts.questions(entries, self.s.embed, len(entries), rng):
                k = by_chunk.get(q["passage_id"])
                if k in wanted:
                    defined.setdefault(k, []).append(q)
        pools = [self._pool(k, n, rng, seen, defined, near) for k in wanted]
        if near:                       # the pages just read, then worked problems, then the rest
            pools = [sorted((q for p in pools for q in p), key=lambda q: 1
                            if q["kind"] == "computed" else 2 * (q["passage_id"] not in near))]
        out: list = []
        asked: set = set()
        while len(out) < n and any(pools):
            for pool in pools:
                while pool and len(out) < n:
                    q = pool.pop(0)
                    if q["question"] not in asked:     # two notes can say the same
                        asked.add(q["question"])
                        out.append(q)
                        break
        return self._show(out)

    def _spread(self, pick: list, n: int) -> list:
        """The first n topics, taking courses in turn."""
        by: OrderedDict = OrderedDict()
        for k in pick:
            by.setdefault(self.s.meta["constellations"][k]["course"], []).append(k)
        out: list = []
        while len(out) < n and any(by.values()):
            for ks in by.values():
                if ks and len(out) < n:
                    out.append(ks.pop(0))
        return out

    def _show(self, qs: list) -> list:
        cons = self.s.meta["constellations"]
        with self._lock:
            for q in qs:
                self.open[q["id"]] = q
            while len(self.open) > KEEP:
                self.open.popitem(last=False)
        return [{"id": q["id"], "kind": q["kind"], "question": q["question"],
                 "options": list(q["options"]), "course": q["course"],
                 "unchecked": bool(q.get("unchecked")),
                 "course_name": self.s.course_name(q["course"]), "topic": q["topic"],
                 "topic_name": cons[q["topic"]]["name"]} for q in qs]

    def key(self, ids: list) -> list:
        """The answers, for a quiz printed on paper."""
        out = []
        for q in (self.open[i] for i in ids if i in self.open):
            a = q["answer"]
            out.append(str(q["options"][a] if q.get("options") and isinstance(a, int) else a))
        return out

    def flag(self, qid: str) -> dict:
        """The student says a question is bad: it is never asked again."""
        q = self.open.get(qid)
        if q is None:
            raise KeyError("That question is gone.")
        desk = self.s.desk
        key = (f"{q['generator']}@{memory.key_of(self.s.meta['constellations'][q['topic']])}"
               if q["kind"] == "computed" else q["id"][:-1])
        with desk._lock:
            if key not in desk.data["flagged"]:
                desk.data["flagged"].append(key)
                desk._save()
        return {"ok": True}

    def answer(self, qid: str, given: str) -> dict:
        q = self.open.get(qid)
        if q is None:
            raise KeyError("That question is gone. Start a new quiz.")
        self.last_used = time.time()
        opts, right, mis = q.get("options") or [], q["answer"], None
        if opts:
            right = opts[q["answer"]] if isinstance(q["answer"], int) else q["answer"]
            ok = given == right
            labels = q.get("misconceptions") or []
            if not ok and given in opts and opts.index(given) < len(labels):
                mis = labels[opts.index(given)]
            why = q.get("explanation", "")
        else:
            g = quizgen.grade_short(given, q, self.s.slm if self.s.slm.ready() else None)
            ok, why = g["correct"], g["feedback"]
        star = self.s.index.get((q["course"], q.get("passage_id")), -1)
        first = not q.get("answered")          # a double click is one answer
        q["answered"] = True
        mem = self.s.review(q["topic"], 3 if ok else 1, False) if first else None
        if first:
            self._record(q, ok)
        why = " ".join(str(why or "").split()) if q["kind"] != "computed" else why
        return {"correct": ok, "answer": str(right), "explanation":
                "" if why == q.get("evidence") else why,
                "evidence": q.get("evidence") or "", "misconception": mis,
                "file": (q.get("file") or "").replace("\\", "/").split("/")[-1],
                "where": q.get("where") or "", "star": star, "memory": mem}

    # -- the score -----------------------------------------------------------
    @property
    def _log_path(self) -> str:
        return os.path.join(self.s.data_dir, "personal", LOG)

    def _record(self, q: dict, ok: bool) -> None:
        row = {"t": round(time.time()), "id": q["id"], "kind": q["kind"], "ok": ok,
               "course": q["course"], "topic": memory.key_of(self.s.meta["constellations"][q["topic"]])}
        if q["kind"] == "computed":
            row.update(generator=q["generator"], seed=q["seed"])
        os.makedirs(os.path.dirname(self._log_path), exist_ok=True)
        with self._lock, open(self._log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def log(self) -> list:
        out = []
        try:
            with open(self._log_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        out.append(json.loads(line))
                    except ValueError:         # a line cut short by a power loss
                        continue
        except OSError:
            pass
        return out

    def mistakes(self, course: str | None, n: int) -> list:
        """Questions last answered wrong, newest first, rebuilt exactly."""
        last: dict = {}
        for r in self.log():
            last.pop(r["id"], None)
            last[r["id"]] = r
        keys = {memory.key_of(k): k["id"] for k in self.s.meta["constellations"]}
        rng, out, cache = random.Random(), [], {}
        for r in reversed(list(last.values())):
            cid, topic = r["course"], keys.get(r["topic"])
            if r["ok"] or topic is None or cid not in self.s.chunks or course and cid != course:
                continue
            if r["kind"] == "computed":
                try:
                    q = problem(r["generator"], r["seed"])
                except (KeyError, RuntimeError):
                    continue
            elif r["kind"] == "cloze":
                q = self.bank(cid).items.get(r["id"])
            else:
                if cid not in cache:
                    g = self.glossary(cid).entries
                    cache[cid] = [x for _ in (0, 1) for x in
                                  concepts.questions(g, self.s.embed, len(g), rng)]
                q = next((x for x in cache[cid] if x["id"][:-1] == r["id"][:-1]), None)
            if q:
                out.append({**q, "course": cid, "topic": topic})
            if len(out) == n:
                break
        return out

    def progress(self, course: str | None = None) -> dict:
        """Topic by topic: what is ready, what was asked, how it went."""
        rows = [r for r in self.log() if not course or r["course"] == course]
        done: dict = {}
        for r in rows:
            done.setdefault(r["topic"], []).append(r["ok"])
        mem = {m["id"]: m for m in self.s.memory(False)}
        defined: Counter = Counter()
        courses = [course] if course else list(self.s.chunks)
        for cid in courses:
            for e in self.glossary(cid).entries:
                defined[self.topic_of(cid, e["chunk"])] += 1
        out = []
        for k in self.s.meta["constellations"]:
            if course and k["course"] != course:
                continue
            marks = done.get(memory.key_of(k), [])
            out.append({"id": k["id"], "course": k["course"], "name": k["name"],
                        "size": k["size"], "ready": len(self.ready(k["id"])) + defined[k["id"]],
                        "asked": len(marks), "right": sum(marks),
                        "recent": sum(marks[-10:]) / len(marks[-10:]) if marks else None,
                        "recall": round(memory.recall(mem[k["id"]]), 3) if mem[k["id"]]["reps"] else None})
        days = {time.strftime("%Y-%m-%d", time.localtime(r["t"])) for r in self.log()}
        streak, day = 0, time.time()
        if time.strftime("%Y-%m-%d", time.localtime(day)) not in days:
            day -= 86400                       # today can still be saved
        while time.strftime("%Y-%m-%d", time.localtime(day)) in days:
            streak, day = streak + 1, day - 86400
        wrong = {}
        for r in rows:
            wrong[r["id"]] = not r["ok"] and r["id"][:-1] not in self.s.desk.data["flagged"]
        return {"topics": out, "asked": len(rows), "right": sum(r["ok"] for r in rows),
                "streak": streak, "mistakes": sum(wrong.values())}

    # -- background reader -------------------------------------------------
    def _busy(self) -> bool:
        job = getattr(self.s, "job", None)          # notes are being read: they come first
        return (self.closed or self.s._ask_lock.locked()
                or (job is not None and job.state["status"] == "running")
                or time.time() - max(self.last_used, self.s.last_used) < IDLE_SECONDS)

    def read_forever(self) -> None:
        """Names topics, then fills every topic's bank, whenever the student
        is not using the model. Topics they asked for come first."""
        s, named, defined = self.s, False, set()
        while not self.closed:
            time.sleep(3)
            if self.closed or not s.slm.ready() or self._busy():
                continue
            try:
                if not named:
                    named = s.title_topics(self._busy)
                    continue
                todo = next((k for k in self._want if len(self.ready(k)) < BANK_GOAL
                             and self._candidates(k)), None)
                if todo is None and _on_battery():
                    time.sleep(30)             # nobody is waiting for these
                    continue
                if todo is None:
                    cid = next((c for c in s.chunks if c not in defined), None)
                    if cid is not None:
                        found = concepts.candidates(s.chunks[cid], s.find_definitions, s.good_card)
                        if self.glossary(cid).build(found, s.course_name(cid), s.slm, self._busy):
                            defined.add(cid)
                            s._build_cards()
                        continue
                    thin = [k["id"] for k in s.meta["constellations"]
                            if len(self.ready(k["id"])) < BANK_GOAL and self._candidates(k["id"])]
                    if not thin:
                        time.sleep(30)
                        continue
                    todo = min(thin, key=lambda k: len(self.ready(k)))
                while not self._busy() and len(self.ready(todo)) < BANK_GOAL:
                    if self.check_one(todo) is None:
                        break
            except Exception as e:  # noqa: BLE001 - never takes the app down
                print(f"[quiz] {e}")
                time.sleep(20)
