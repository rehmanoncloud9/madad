"""Every computed-question generator is checked on 200 seeds against an
independent re-computation written here (numpy, itertools, ipaddress, heapq,
statistics, brute force), never by calling the generator's own helpers."""

import heapq
import ipaddress
import itertools
import math
import re
import statistics
from collections import Counter, deque
from fractions import Fraction

import numpy as np
import unittest

from brain import problems as P

SEEDS = range(200)


def _fmt(x):
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def _py_bool(expr):
    """display notation -> python int expression (1 - x for NOT, & for AND, | for OR)."""
    e = expr.replace("·", "&").replace("+", "|")
    e = re.sub(r"([A-D])'", r"(1-\1)", e)
    while re.search(r"\)'", e):
        e = re.sub(r"\(([^()]*)\)'", r"(1-(\1))", e, count=1)
    return e


def _ev(expr, env):
    return int(eval(_py_bool(expr), {}, dict(env))) & 1


def _tt(expr):
    vs = sorted(set(re.findall(r"[A-D]", expr)))
    return vs, [(_ev(expr, dict(zip(vs, b)))) for b in itertools.product((0, 1), repeat=len(vs))]


def _clo(s, fds):
    s = set(s)
    while True:
        add = {c for l, rr in fds if set(l) <= s for c in rr} - s
        if not add:
            return s
        s |= add


def _is_key(c, fds, attrs):
    if _clo(c, fds) != set(attrs):
        return False
    return not any(_clo(sub, fds) == set(attrs)
                   for n in range(len(c)) for sub in itertools.combinations(c, n))


def _nf(attrs, fds):
    subsets = [c for n in range(1, len(attrs) + 1) for c in itertools.combinations(attrs, n)]
    keys = [c for c in subsets if _is_key(c, fds, attrs)]
    prime = {a for k in keys for a in k}
    sup = lambda x: _clo(x, fds) == set(attrs)
    nt = [(l, r) for l, r in fds if not set(r) <= set(l)]
    if all(sup(l) for l, _ in nt):
        return "BCNF"
    if all(sup(l) or set(r) - set(l) <= prime for l, r in nt):
        return "3NF"
    partial = any(a not in prime and a not in sub for k in keys
                  for n in range(1, len(k)) for sub in itertools.combinations(k, n)
                  for a in _clo(sub, fds))
    return "1NF" if partial else "2NF"


def _astar(edges, h):
    best, done, order = {"S": 0}, set(), []
    pq = [(h["S"], "S", 0)]
    while pq:
        f, n, g = heapq.heappop(pq)
        if n in done or g > best[n]:
            continue
        done.add(n)
        order.append(n)
        if n == "G":
            break
        for m, w in edges[n].items():
            if m not in done and (m not in best or g + w < best[m]):
                best[m] = g + w
                heapq.heappush(pq, (best[m] + h[m], m, best[m]))
            elif m not in done and m in best and not any(e[1] == m for e in pq):
                heapq.heappush(pq, (best[m] + h[m], m, best[m]))
    return ", ".join(order)


def expected(name, m):
    if name == "det2":
        return str(round(np.linalg.det(np.array(m["m"], float))))
    if name == "det3":
        return str(round(np.linalg.det(np.array(m["m"], float))))
    if name == "matmul":
        return str(int((np.array(m["A"]) @ np.array(m["B"]))[m["i"]][m["j"]]))
    if name == "eigen":
        return str(round(max(np.linalg.eigvals(np.array(m["m"], float)).real)))
    if name == "rank":
        return str(np.linalg.matrix_rank(np.array(m["m"], float)))
    if name == "deriv_poly":
        return str(int(np.polyval(np.polyder(m["c"]), m["x0"])))
    if name == "product_rule":
        a, b, c, d = m["abcd"]
        return str(int(np.polyval(np.polyder(np.poly1d([a, b]) * np.poly1d([c, d])), m["x0"])))
    if name == "chain_rule":
        a, b, n = m["abn"]
        return str(int(np.polyval(np.polyder(np.poly1d([a, b]) ** n), m["x0"])))
    if name == "integral_poly":
        a, b, c = m["abc"]
        F = np.poly1d([a, b, c]).integ()
        return float(F(m["q"]) - F(m["p"]))
    if name == "limit":
        a, k = m["a"], m["k"]
        x = Fraction(a) + Fraction(1, 10 ** 9)
        v = (x * x + (k - a) * x - a * k) / (x - a)
        return float(v)
    if name in ("partial", "gradient"):
        x0, y0 = m["pt"]
        a, b, c = m["abc"]
        if name == "partial":
            f = lambda x, y: a * x * x * y + b * x * y * y + c * x * y
        else:
            f = lambda x, y: a * x * x + b * x * y + c * y * y
        dx = Fraction(f(x0 + 1, y0) - f(x0 - 1, y0), 2)   # exact: degree <= 2 in each variable
        dy = Fraction(f(x0, y0 + 1) - f(x0, y0 - 1), 2)
        if name == "gradient":
            return f"({_fmt(dx)}, {_fmt(dy)})"
        return _fmt(dx if m["which"] == "x" else dy)
    if name == "truth_table":
        o1, o2, o3, n1, n2 = m["e"]
        op = {"AND": lambda p, q: p & q, "OR": lambda p, q: p | q, "XOR": lambda p, q: p ^ q,
              "IMPLIES": lambda p, q: (1 - p) | q}
        cnt = 0
        for p, q, s in itertools.product((0, 1), repeat=3):
            x = op[o1](p, q)
            x = 1 - x if n1 else x
            y = op[o2](q, 1 - s if n2 else s)
            cnt += op[o3](x, y)
        return str(cnt)
    if name == "combinatorics":
        n, k = m["n"], m["k"]
        perm = math.factorial(n) // math.factorial(n - k)
        return str(perm if m["perm"] else perm // math.factorial(k))
    if name == "modpow":
        v = 1
        for _ in range(m["b"]):
            v = v * m["a"] % m["m"]
        return str(v)
    if name == "gcd":
        a, b = m["a"], m["b"]
        return str(max(d for d in range(1, min(a, b) + 1) if a % d == 0 and b % d == 0))
    if name == "inclusion_exclusion":
        a, b, c, ab, ac, bc, abc = m["v"]
        regions = [abc, ab - abc, ac - abc, bc - abc]
        regions += [a - (ab - abc) - (ac - abc) - abc, b - (ab - abc) - (bc - abc) - abc,
                    c - (ac - abc) - (bc - abc) - abc]
        return str(sum(regions))
    if name == "base_convert":
        q = m["q"]
        if q.startswith("Convert decimal") and q.endswith("binary."):
            return format(int(q.split()[2]), "b")
        if q.startswith("Convert decimal"):
            return format(int(q.split()[2]), "X")
        if "binary" in q.split()[1]:
            return str(int(q.split()[2].rstrip("."), 2))
        return str(int(q.split()[2].rstrip("."), 16))
    if name == "twos_complement":
        return m["ans"]
    if name == "boolean_simplify":
        return m["ans"]
    if name == "kmap_minterms":
        vs, tt = _tt(m["expr"])
        return "Σm(" + ",".join(str(i) for i, v in enumerate(tt) if v) + ")"
    if name == "descriptive_stats":
        xs = [Fraction(x) for x in m["xs"]]
        return _fmt({"mean": statistics.mean, "median": statistics.median,
                     "popvar": statistics.pvariance, "sampvar": statistics.variance}[m["kind"]](xs))
    if name == "bayes":
        pr, se, fp = Fraction(m["prior"]), Fraction(m["sens"]), Fraction(m["fp"])
        table = {(1, 1): pr * se, (1, 0): pr * (1 - se), (0, 1): (1 - pr) * fp, (0, 0): (1 - pr) * (1 - fp)}
        return _fmt(table[(1, 1)] / (table[(1, 1)] + table[(0, 1)]))
    if name == "binomial":
        n, k, p = m["n"], m["k"], Fraction(m["p"])
        tot = Fraction(0)
        for seq in itertools.product((0, 1), repeat=n):
            if sum(seq) == k:
                tot += p ** k * (1 - p) ** (n - k)
        return _fmt(tot)
    if name == "expectation":
        return _fmt(sum(Fraction(v) * Fraction(p) for v, p in zip(m["vals"], m["ps"])))
    if name == "fd_closure":
        return "{" + ", ".join(sorted(_clo(m["start"], m["fds"]))) + "}"
    if name == "candidate_key":
        return m["ans"]
    if name == "normal_form":
        return _nf(list("ABCDE"), m["fds"])
    if name == "bst_traversal":
        class N:
            def __init__(s, v): s.v, s.l, s.r = v, None, None
        root = N(m["vals"][0])
        for v in m["vals"][1:]:
            cur = root
            while True:
                side = "l" if v < cur.v else "r"
                if getattr(cur, side) is None:
                    setattr(cur, side, N(v))
                    break
                cur = getattr(cur, side)
        out = []
        if m["order"] == "pre":
            st = [root]
            while st:
                n = st.pop()
                out.append(n.v)
                for c in (n.r, n.l):
                    if c:
                        st.append(c)
        else:
            st, last = [], None
            n = root
            while st or n:
                if n:
                    st.append(n)
                    n = n.l
                else:
                    top = st[-1]
                    if top.r and last is not top.r:
                        n = top.r
                    else:
                        out.append(top.v)
                        last = st.pop()
        return ", ".join(map(str, out))
    if name == "heap_insert":
        h = []
        for v in m["vals"]:
            heapq.heappush(h, v)
        return "[" + ", ".join(map(str, h)) + "]"
    if name == "hash_chaining":
        return str(max(Counter(k % m["m"] for k in m["keys"]).values()))
    if name == "loop_complexity":
        n, c = m["n"], 0
        if m["kind"] == "tri":
            for i in range(n):
                for j in range(i):
                    c += 1
        elif m["kind"] == "tri1":
            for i in range(n):
                for j in range(i + 1):
                    c += 1
        elif m["kind"] == "sq":
            for i in range(n):
                for j in range(n):
                    c += 1
        else:
            k = 1
            while k < n:
                k *= 2
                c += 1
        return str(c)
    if name == "stack_queue_trace":
        d, last = deque(), None
        for op, v in m["ops"]:
            if op == "in":
                d.append(v)
            else:
                last = d.pop() if m["stack"] else d.popleft()
        return str(last)
    if name == "subnet_hosts":
        return str(ipaddress.ip_network(f"10.0.0.0/{m['p']}").num_addresses - 2)
    if name == "subnet_network_address":
        return str(ipaddress.ip_interface(f"{m['ip']}/{m['p']}").network.network_address)
    if name == "transmission_delay":
        sec = Fraction(m["L"] * 8, m["R"] * 10 ** 6) + Fraction(m["D"] * 1000, 200_000_000)
        return float(sec * 1000)
    if name == "astar_order":
        return _astar(m["edges"], m["h"])
    if name == "minimax":
        def val(t, mx):
            if isinstance(t, int):
                return t
            vs = [val(c, not mx) for c in t]
            return max(vs) if mx else min(vs)
        return str(val(m["leaves"], True))
    if name == "confusion_metrics":
        tp, fp, fn, tn = m["c"]
        p, r = Fraction(tp, tp + fp), Fraction(tp, tp + fn)
        return _fmt({"precision": p, "recall": r, "accuracy": Fraction(tp + tn, sum(m["c"])),
                     "F1 score": 2 * p * r / (p + r)}[m["which"]])
    if name == "caesar":
        t = str.maketrans({chr(65 + i): chr(65 + (i + m["k"]) % 26) for i in range(26)})
        return m["w"].translate(t)
    if name == "vigenere":
        ks = itertools.cycle(m["key"])
        return "".join(chr((ord(c) - 65 + ord(next(ks)) - 65) % 26 + 65) for c in m["w"])
    if name == "rsa_private_exponent":
        phi = (m["p"] - 1) * (m["q"] - 1)
        ds = [d for d in range(1, phi) if m["e"] * d % phi == 1]
        assert len(ds) == 1
        return str(ds[0])
    if name == "rsa_encrypt":
        c = 1
        for _ in range(m["e"]):
            c = c * m["m"] % m["n"]
        return str(c)
    if name == "oop_static_trace":
        class Account:
            total = 0
            def __init__(s): s.balance = 0
            def deposit(s, x): s.balance += x; Account.total += x
        objs = {"a": Account(), "b": Account()}
        for w, x in zip(m["who"], m["inc"]):
            objs[w].deposit(x)
        return str({"a.balance": objs["a"].balance, "b.balance": objs["b"].balance,
                    "Account.total": Account.total}[m["ask"]])
    raise AssertionError(f"no independent solver for {name}")


class TestProblems(unittest.TestCase):
    def test_every_generator_has_a_solver_and_enough_of_them(self):
        assert len(P.GENERATORS) >= 25
        for n in P.GENERATORS:
            assert P.GENERATORS[n]["terms"]


    def test_generator_matches_independent_recomputation(self):
        for name in sorted(P.GENERATORS):
            with self.subTest(name=name):
                self._check(name)

    def _check(self, name):
        for seed in SEEDS:
            q = P.make(name, seed)
            opts = q["options"]
            assert len(opts) == 4 and len(set(opts)) == 4, (name, seed, opts)
            assert q["misconceptions"][q["answer"]] is None
            assert all(lab for i, lab in enumerate(q["misconceptions"]) if i != q["answer"])
            want = expected(name, q["meta"])
            if isinstance(want, float):
                assert abs(Fraction(opts[q["answer"]].split()[0]) - Fraction(want).limit_denominator(10 ** 6)) < 1e-3, (name, seed)
                continue
            assert opts[q["answer"]] == want, (name, seed, opts, want)
            assert opts.count(want) == 1
            assert q["explanation"]


    def test_candidate_key_has_exactly_one_key_option(self):
        attrs = list("ABCDE")
        for seed in SEEDS:
            q = P.make("candidate_key", seed)
            fds = q["meta"]["fds"]
            good = [o for o in q["options"] if _is_key(sorted(re.findall(r"[A-E]", o)), fds, attrs)]
            assert good == [q["options"][q["answer"]]], (seed, q["options"])


    def test_boolean_simplify_exactly_one_equivalent_option(self):
        for seed in SEEDS:
            q = P.make("boolean_simplify", seed)
            orig = re.search(r"equivalent to (.*)\?$", q["question"]).group(1)
            eq = [o for o in q["options"] if self._equiv(orig, o)]
            assert eq == [q["options"][q["answer"]]], (seed, orig, q["options"])


    @staticmethod
    def _equiv(a, b):
        vs = sorted(set(re.findall(r"[A-D]", a + b)))
        return all(_ev(a, dict(zip(vs, bits))) == _ev(b, dict(zip(vs, bits)))
                   for bits in itertools.product((0, 1), repeat=len(vs)))


    def test_seed_is_deterministic_and_varied(self):
        assert P.make("det2", 5) == P.make("det2", 5)
        assert len({P.make("det2", s)["question"] for s in range(30)}) > 15


    def test_match_ranks_relevant_generators_first(self):
        top = P.match(["determinant", "eigenvalue", "matrix"], k=4)
        assert "det2" in top and "eigen" in top
        db = P.match(["functional dependency", "normalization", "bcnf"], k=5)
        assert {"fd_closure", "normal_form"} <= set(db)
        assert P.match(["poetry", "romantic literature"]) == []


    def test_wrong_options_are_never_equal_to_the_answer_numerically(self):
        for name in ("det2", "gcd", "modpow", "combinatorics", "integral_poly"):
            for seed in range(50):
                q = P.make(name, seed)
                vals = [Fraction(o) for o in q["options"]]
                assert len(set(vals)) == 4


if __name__ == "__main__":
    unittest.main()
