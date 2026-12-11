"""Computed questions: seeded generators whose answers are calculated exactly.

Every generator builds one problem from a random seed, computes the right answer
with integers or fractions, writes a worked solution, and builds the wrong
options from real mistakes. Each wrong option carries a misconception label, so a
student who picks it can be told what they did. Nothing here needs a model.

    make(name, seed)                 -> question dict (kind "computed")
    match(course_terms, embed=None)  -> generator names ranked for a course
"""

from __future__ import annotations

import hashlib
import itertools
import math
import random
import re
from decimal import Decimal
from fractions import Fraction


class _Retry(Exception):
    pass


GENERATORS: dict = {}


def gen(name: str, *terms: str):
    def deco(fn):
        GENERATORS[name] = {"fn": fn, "terms": list(terms)}
        return fn
    return deco


def fmt(x) -> str:
    if isinstance(x, Fraction):
        if x.denominator == 1:
            return str(x.numerator)
        return f"{x.numerator}/{x.denominator}"
    return str(x)


def _dec(x: Fraction) -> str:
    """Decimal text when exact, else a fraction."""
    d = x.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d != 1:
        return fmt(x)
    s = format(Decimal(x.numerator) / Decimal(x.denominator), "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def _mk(q, ans, wrongs, steps, meta, pad=False):
    ans = str(ans)
    seen, opts = {ans}, []
    for v, label in wrongs:
        v = str(v)
        if v not in seen:
            seen.add(v)
            opts.append((v, label))
    if pad and len(opts) < 3:
        try:
            a = Fraction(ans)
        except (ValueError, ZeroDivisionError):
            a = None
        if a is not None:
            for d in (1, -1, 2, -2, 3, -3, 10):
                v = fmt(a + d)
                if v not in seen:
                    seen.add(v)
                    opts.append((v, "arithmetic slip"))
                if len(opts) >= 3:
                    break
    if len(opts) < 3:
        raise _Retry
    return {"q": q, "ans": ans, "wrongs": opts[:3], "steps": steps, "meta": meta}


# ---------------------------------------------------------------- linear algebra
@gen("det2", "determinant", "matrix", "linear algebra", "inverse", "invertible")
def g_det2(r):
    a, b, c, d = (r.randint(-5, 9) for _ in range(4))
    ans = a * d - b * c
    return _mk(f"Find the determinant of the matrix [[{a}, {b}], [{c}, {d}]].", ans,
               [(a * d + b * c, "added the cross products instead of subtracting"),
                (a * c - b * d, "multiplied the wrong pairs of entries"),
                (a * d, "forgot to subtract bc"),
                (b * c - a * d, "reversed the order of the subtraction")],
               [f"det = ad - bc = ({a})({d}) - ({b})({c})", f"= {a*d} - {b*c} = {ans}"],
               {"m": [[a, b], [c, d]], "ans": ans}, pad=True)


@gen("det3", "determinant", "matrix", "linear algebra", "cofactor", "expansion")
def g_det3(r):
    m = [[r.randint(-3, 5) for _ in range(3)] for _ in range(3)]
    (a, b, c), (d, e, f), (g, h, i) = m
    t1, t2, t3 = a * (e * i - f * h), b * (d * i - f * g), c * (d * h - e * g)
    ans = t1 - t2 + t3
    return _mk(f"Find the determinant of the 3x3 matrix {m}.", ans,
               [(t1 + t2 + t3, "forgot the alternating signs in the cofactor expansion"),
                (a * e * i, "multiplied only the main diagonal"),
                (a * e * i + b * f * g + c * d * h, "used only one set of diagonals"),
                (t1 - t2 - t3, "sign error on the third cofactor")],
               [f"Expand along row 1: {a}*({e*i - f*h}) - {b}*({d*i - f*g}) + {c}*({d*h - e*g})",
                f"= {t1} - {t2} + {t3} = {ans}"], {"m": m, "ans": ans}, pad=True)


@gen("matmul", "matrix multiplication", "matrix product", "matrices", "linear algebra")
def g_matmul(r):
    A = [[r.randint(-3, 5) for _ in range(2)] for _ in range(2)]
    B = [[r.randint(-3, 5) for _ in range(2)] for _ in range(2)]
    i, j = r.randint(0, 1), r.randint(0, 1)
    ans = sum(A[i][k] * B[k][j] for k in range(2))
    rows = sum(A[i][k] * B[j][k] for k in range(2))
    ent = A[i][j] * B[i][j]
    ba = sum(B[i][k] * A[k][j] for k in range(2))
    return _mk(f"Let A = {A} and B = {B}. What is the entry in row {i+1}, column {j+1} of AB?",
               ans, [(rows, "took row times row instead of row times column"),
                     (ent, "multiplied entries position by position"),
                     (ba, "computed BA instead of AB")],
               [f"Row {i+1} of A dotted with column {j+1} of B:",
                f"{A[i][0]}*{B[0][j]} + {A[i][1]}*{B[1][j]} = {ans}"],
               {"A": A, "B": B, "i": i, "j": j, "ans": ans}, pad=True)


@gen("eigen", "eigenvalue", "eigenvector", "characteristic polynomial", "linear algebra")
def g_eigen(r):
    for _ in range(200):
        l1, l2 = r.sample(range(-4, 7), 2)
        a = r.randint(-3, 6)
        dd = l1 + l2 - a
        bc = a * dd - l1 * l2
        if bc == 0:
            b, c = 0, r.randint(1, 4)
        else:
            divs = [x for x in range(1, abs(bc) + 1) if bc % x == 0]
            b = r.choice(divs) * r.choice((1, -1))
            c = bc // b
        if abs(b) <= 9 and abs(c) <= 9:
            break
    hi, lo = max(l1, l2), min(l1, l2)
    return _mk(f"What is the larger eigenvalue of the matrix [[{a}, {b}], [{c}, {dd}]]?", hi,
               [(lo, "picked the smaller root"),
                (a + dd, "used the trace instead of an eigenvalue"),
                (a * dd - b * c, "used the determinant instead of an eigenvalue"),
                (-hi, "sign error in the characteristic polynomial"),
                (max(a, dd), "read an eigenvalue off the diagonal")],
               [f"lambda^2 - ({a + dd})lambda + ({a*dd - b*c}) = 0",
                f"Roots are {l1} and {l2}; the larger is {hi}."],
               {"m": [[a, b], [c, dd]], "ans": hi}, pad=True)


def _rank(m):
    M = [[Fraction(x) for x in row] for row in m]
    rk, col = 0, 0
    while rk < len(M) and col < len(M[0]):
        p = next((i for i in range(rk, len(M)) if M[i][col] != 0), None)
        if p is None:
            col += 1
            continue
        M[rk], M[p] = M[p], M[rk]
        for i in range(len(M)):
            if i != rk and M[i][col] != 0:
                f = M[i][col] / M[rk][col]
                M[i] = [x - f * y for x, y in zip(M[i], M[rk])]
        rk += 1
        col += 1
    return rk


@gen("rank", "rank", "row reduction", "gaussian elimination", "linear independence", "linear algebra")
def g_rank(r):
    target = r.choice((1, 2, 3))
    r1 = [r.randint(-3, 4) for _ in range(3)]
    r2 = [r.randint(-3, 4) for _ in range(3)]
    r3 = [r.randint(-3, 4) for _ in range(3)]
    if target == 2:
        r3 = [r.randint(-2, 2) * x + r.randint(-2, 2) * y for x, y in zip(r1, r2)]
    elif target == 1:
        r2 = [r.randint(-3, 3) * x for x in r1]
        r3 = [r.randint(-3, 3) * x for x in r1]
    m = [r1, r2, r3]
    rk = _rank(m)
    w = [(3, "counted non-zero rows without row reducing"),
         (3 - rk, "confused rank with nullity"), (0, "thought a nonzero matrix could have rank 0"),
         (1, "miscounted pivots"), (2, "miscounted pivots")]
    return _mk(f"What is the rank of the matrix {m}?", rk, w,
               ["Row reduce to echelon form and count the pivots.", f"There are {rk} pivots, so rank = {rk}."],
               {"m": m, "ans": rk})


# ---------------------------------------------------------------------- calculus
@gen("deriv_poly", "derivative", "differentiation", "polynomial", "calculus", "slope")
def g_deriv(r):
    a, b, c, d = r.randint(1, 5), r.randint(-5, 5), r.randint(-6, 6), r.randint(1, 9)
    x0 = r.randint(-3, 4)
    ans = 3 * a * x0 ** 2 + 2 * b * x0 + c
    return _mk(f"Let f(x) = {a}x^3 + ({b})x^2 + ({c})x + {d}. Find f'({x0}).", ans,
               [(a * x0 ** 2 + b * x0 + c, "forgot to multiply by the exponent"),
                (ans + d, "differentiated the constant term as if it stayed"),
                (a * x0 ** 3 + b * x0 ** 2 + c * x0 + d, "evaluated f instead of f'"),
                (3 * a * x0 ** 2 + 2 * b * x0 + c * x0, "multiplied the linear term by x again")],
               [f"f'(x) = {3*a}x^2 + {2*b}x + {c}", f"f'({x0}) = {ans}"],
               {"c": [a, b, c, d], "x0": x0, "ans": ans}, pad=True)


@gen("product_rule", "product rule", "derivative", "differentiation", "calculus")
def g_product(r):
    a, b, c, d = r.randint(1, 4), r.randint(-4, 4), r.randint(1, 4), r.randint(-4, 4)
    x0 = r.randint(-3, 3)
    ans = a * (c * x0 + d) + c * (a * x0 + b)
    return _mk(f"Let f(x) = ({a}x + {b})({c}x + {d}). Using the product rule, find f'({x0}).", ans,
               [(a * c, "multiplied the two derivatives instead of using the product rule"),
                (a * (c * x0 + d), "differentiated only the first factor"),
                (a * (c * x0 + d) - c * (a * x0 + b), "used a minus sign in the product rule"),
                ((a * x0 + b) * (c * x0 + d), "evaluated f instead of f'")],
               ["f' = u'v + uv'", f"= {a}({c*x0+d}) + {c}({a*x0+b}) = {ans}"],
               {"abcd": [a, b, c, d], "x0": x0, "ans": ans}, pad=True)


@gen("chain_rule", "chain rule", "derivative", "composite", "differentiation", "calculus")
def g_chain(r):
    a, b, n = r.randint(2, 5), r.randint(-4, 4), r.randint(2, 5)
    x0 = r.randint(-2, 3)
    u = a * x0 + b
    ans = n * a * u ** (n - 1)
    return _mk(f"Let f(x) = ({a}x + {b})^{n}. Find f'({x0}).", ans,
               [(n * u ** (n - 1), "forgot the derivative of the inner function"),
                (a * u ** (n - 1), "forgot to bring down the exponent"),
                (n * a * u ** n, "did not lower the exponent"),
                (u ** n, "evaluated f instead of f'")],
               [f"f'(x) = {n}({a}x+{b})^{n-1} * {a}", f"f'({x0}) = {n}*{u}^{n-1}*{a} = {ans}"],
               {"abn": [a, b, n], "x0": x0, "ans": ans}, pad=True)


@gen("integral_poly", "integral", "integration", "antiderivative", "definite integral", "calculus", "area")
def g_integral(r):
    a, b, c = r.randint(1, 6), r.randint(-4, 4), r.randint(-5, 5)
    p = r.randint(-2, 1)
    q = p + r.randint(1, 3)

    def F(x):
        return Fraction(a, 3) * x ** 3 + Fraction(b, 2) * x ** 2 + c * x
    ans = F(q) - F(p)
    return _mk(f"Evaluate the definite integral of {a}x^2 + ({b})x + ({c}) from x = {p} to x = {q}.",
               fmt(ans),
               [(fmt(a * (q ** 3 - p ** 3) + b * (q ** 2 - p ** 2) + c * (q - p)),
                 "forgot to divide by the new exponent when integrating"),
                (fmt(F(q)), "evaluated only at the upper limit"),
                (fmt(F(q) + F(p)), "added the limits instead of subtracting"),
                (fmt(F(p) - F(q)), "subtracted in the wrong order")],
               ["Antiderivative F(x) = (a/3)x^3 + (b/2)x^2 + cx", f"F({q}) - F({p}) = {fmt(ans)}"],
               {"abc": [a, b, c], "p": p, "q": q, "ans": fmt(ans)}, pad=True)


@gen("limit", "limit", "limits", "continuity", "calculus", "indeterminate")
def g_limit(r):
    a, k = r.randint(-4, 5), r.randint(-4, 5)
    ans = a + k
    num = f"x^2 + ({k - a})x + ({-a * k})"
    return _mk(f"Find the limit as x approaches ({a}) of ({num}) / (x - ({a})).", ans,
               [(0, "substituted and read 0/0 as 0"),
                ("does not exist", "treated 0/0 as undefined instead of factoring"),
                (a - k, "sign error after factoring"), (k, "dropped the limit point after cancelling"),
                (a * k, "multiplied instead of adding")],
               [f"Factor the numerator: (x - ({a}))(x + ({k}))",
                f"Cancel, then substitute x = {a}: {a} + {k} = {ans}"],
               {"a": a, "k": k, "ans": ans}, pad=True)


# ------------------------------------------------------------------ multivariable
@gen("partial", "partial derivative", "multivariable", "several variables", "calculus")
def g_partial(r):
    a, b, c = r.randint(1, 4), r.randint(1, 4), r.randint(-3, 3)
    x0, y0 = r.randint(-2, 3), r.randint(-2, 3)
    fx = 2 * a * x0 * y0 + b * y0 ** 2 + c * y0
    fy = a * x0 ** 2 + 2 * b * x0 * y0 + c * x0
    which = r.choice("xy")
    ans, other = (fx, fy) if which == "x" else (fy, fx)
    f0 = a * x0 ** 2 * y0 + b * x0 * y0 ** 2 + c * x0 * y0
    return _mk(f"Let f(x, y) = {a}x^2*y + {b}x*y^2 + ({c})xy. Find the partial derivative with respect to {which} at ({x0}, {y0}).",
               ans, [(other, "differentiated with respect to the wrong variable"),
                     (fx + fy, "differentiated with respect to both variables"),
                     (f0, "evaluated the function instead of the partial derivative")],
               ["Treat the other variable as a constant.", f"Result at ({x0}, {y0}) = {ans}"],
               {"abc": [a, b, c], "pt": [x0, y0], "which": which, "ans": ans}, pad=True)


@gen("gradient", "gradient", "multivariable", "partial derivative", "steepest", "calculus")
def g_gradient(r):
    a, b, c = r.randint(1, 4), r.randint(-3, 3), r.randint(1, 4)
    x0, y0 = r.randint(-2, 3), r.randint(-2, 3)
    gx, gy = 2 * a * x0 + b * y0, b * x0 + 2 * c * y0
    ans = f"({gx}, {gy})"
    return _mk(f"Find the gradient of f(x, y) = {a}x^2 + ({b})xy + {c}y^2 at the point ({x0}, {y0}).",
               ans, [(f"({gy}, {gx})", "swapped the two components"),
                     (f"({2*a*x0}, {2*c*y0})", "dropped the cross term"),
                     (f"({2*a*x0 + b}, {b*x0 + 2*c*y0})", "treated the other variable as 1"),
                     (f"({gx + gy}, {gx + gy})", "added the components")],
               ["grad f = (2ax + by, bx + 2cy)", f"At ({x0}, {y0}): {ans}"],
               {"abc": [a, b, c], "pt": [x0, y0], "ans": ans})


# -------------------------------------------------------------------- discrete maths
_OPS = {"AND": lambda p, q: p and q, "OR": lambda p, q: p or q,
        "XOR": lambda p, q: p != q, "IMPLIES": lambda p, q: (not p) or q}


def _tt_eval(e, p, q, s):
    o1, o2, o3, n1, n2 = e
    x = _OPS[o1](p, q)
    y = _OPS[o2](q, (not s) if n2 else s)
    if n1:
        x = not x
    return _OPS[o3](x, y)


@gen("truth_table", "truth table", "propositional logic", "boolean", "logic", "implication", "discrete")
def g_tt(r):
    o1, o2, o3 = (r.choice(list(_OPS)) for _ in range(3))
    n1, n2 = r.random() < 0.4, r.random() < 0.4
    e = (o1, o2, o3, n1, n2)
    left = f"{'NOT ' if n1 else ''}(p {o1} q)"
    right = f"(q {o2} {'NOT ' if n2 else ''}s)"
    cnt = sum(_tt_eval(e, p, q, s) for p, q, s in itertools.product((False, True), repeat=3))
    return _mk(f"In the truth table of ({left}) {o3} {right}, in how many of the 8 rows is the expression true?",
               cnt, [(8 - cnt, "counted the false rows"), (4, "assumed half the rows are true"),
                     (cnt + 1, "off by one row"), (cnt - 1, "off by one row")],
               ["Evaluate the expression for all 8 combinations of p, q, s.", f"True in {cnt} rows."],
               {"e": list(e), "ans": cnt}, pad=True)


@gen("combinatorics", "combinations", "permutations", "counting", "binomial coefficient", "discrete", "choose")
def g_comb(r):
    n = r.randint(5, 10)
    k = r.randint(2, min(4, n - 1))
    perm = r.random() < 0.5
    ans = math.perm(n, k) if perm else math.comb(n, k)
    word = (f"In how many ways can {k} different books be arranged in order on a shelf from {n} different books?" if perm
            else f"In how many ways can a committee of {k} be chosen from {n} people?")
    return _mk(word, ans,
               [(math.comb(n, k) if perm else math.perm(n, k),
                 "ignored order" if perm else "counted order when it does not matter"),
                (n ** k, "allowed repetition"), (n * k, "multiplied n and k"),
                (math.comb(n + k - 1, k), "used the formula for selection with repetition")],
               [f"{'P' if perm else 'C'}({n},{k}) = {ans}"], {"n": n, "k": k, "perm": perm, "ans": ans}, pad=True)


@gen("modpow", "modular arithmetic", "congruence", "modulo", "mod", "number theory", "discrete")
def g_modpow(r):
    a, b, m = r.randint(2, 12), r.randint(3, 9), r.randint(5, 13)
    ans = pow(a, b, m)
    return _mk(f"Compute {a}^{b} mod {m}.", ans,
               [((a * b) % m, "multiplied the base and exponent"), (pow(a, b - 1, m), "used one fewer factor"),
                ((a + b) % m, "added the base and exponent"), (pow(a, b, m + 1), "reduced modulo the wrong number")],
               ["Reduce after each multiplication.", f"{a}^{b} mod {m} = {ans}"],
               {"a": a, "b": b, "m": m, "ans": ans}, pad=True)


@gen("gcd", "gcd", "greatest common divisor", "euclidean algorithm", "divisibility", "number theory", "discrete")
def g_gcd(r):
    g = r.randint(2, 9)
    a, b = g * r.randint(2, 12), g * r.randint(2, 12)
    if a == b:
        raise _Retry
    d = math.gcd(a, b)
    return _mk(f"What is gcd({a}, {b})?", d,
               [(a * b // d, "gave the lcm"), (min(a, b), "took the smaller number"),
                (abs(a - b), "gave the difference"), (1, "assumed they are coprime")],
               ["Apply the Euclidean algorithm.", f"gcd = {d}"], {"a": a, "b": b, "ans": d}, pad=True)


@gen("inclusion_exclusion", "inclusion-exclusion", "sets", "set", "union", "cardinality", "discrete", "venn")
def g_incl(r):
    ab, ac, bc = r.randint(2, 8), r.randint(2, 8), r.randint(2, 8)
    abc = r.randint(0, min(ab, ac, bc))
    a, b, c = (r.randint(max(ab, ac, bc) + 2, 40) for _ in range(3))
    ans = a + b + c - ab - ac - bc + abc
    return _mk(f"|A| = {a}, |B| = {b}, |C| = {c}, |A∩B| = {ab}, |A∩C| = {ac}, |B∩C| = {bc}, |A∩B∩C| = {abc}. Find |A∪B∪C|.",
               ans, [(ans - abc, "forgot to add the triple intersection back"),
                     (a + b + c, "added the sizes without removing overlaps"),
                     (ans - 2 * abc, "subtracted the triple intersection"),
                     (a + b + c - ab - ac - bc - abc, "subtracted the triple intersection")],
               ["Add singles, subtract pairs, add the triple.", f"= {ans}"],
               {"v": [a, b, c, ab, ac, bc, abc], "ans": ans}, pad=True)


# -------------------------------------------------------------------- logic design
@gen("base_convert", "binary", "hexadecimal", "number systems", "base conversion", "digital logic", "decimal")
def g_base(r):
    kind = r.choice(("d2b", "b2d", "h2d", "d2h"))
    if kind == "d2b":
        n = r.randint(9, 250)
        ans = format(n, "b")
        w = [(ans[::-1], "read the remainders in the wrong order"), (format(n - 1, "b"), "off by one"),
             (format(n + 1, "b"), "off by one"), (format(n ^ 1, "b"), "flipped the last bit")]
        q = f"Convert decimal {n} to binary."
    elif kind == "b2d":
        n = r.randint(9, 250)
        b = format(n, "b")
        ans = n
        w = [(int(b[::-1], 2), "read the bit weights from the wrong end"), (2 * n, "shifted every weight up by one place"),
             (b.count("1"), "counted the 1 bits"), (n + 1, "off by one")]
        q = f"Convert binary {b} to decimal."
    elif kind == "h2d":
        n = r.randint(17, 255)
        h = format(n, "X")
        ans = n
        w = [(int(h[0], 16) * 10 + int(h[1], 16), "used weight 10 instead of 16"),
             (int(h[::-1], 16), "reversed the digits"), (n + 16, "off by one place weight"),
             (int(h[0], 16) + int(h[1], 16), "added the digits")]
        q = f"Convert hexadecimal {h} to decimal."
    else:
        n = r.randint(17, 255)
        ans = format(n, "X")
        w = [(ans[::-1], "read the remainders in the wrong order"), (format(n - 1, "X"), "off by one"),
             (format(n + 16, "X"), "off by one place"), (format(n // 10 * 16 + n % 10, "X"), "treated decimal digits as hex")]
        q = f"Convert decimal {n} to hexadecimal."
    return _mk(q, ans, w, ["Convert using place values or repeated division.", f"Answer: {ans}"],
               {"kind": kind, "n": n, "q": q, "ans": str(ans)}, pad=True)


@gen("twos_complement", "two's complement", "twos complement", "signed numbers", "binary", "digital logic")
def g_twos(r):
    n = r.randint(1, 100)
    if n == 64:
        raise _Retry
    ans = format((256 - n) % 256, "08b")
    return _mk(f"Write -{n} as an 8-bit two's complement number.", ans,
               [(format(128 + n, "08b"), "used sign-magnitude instead of two's complement"),
                (format(255 - n, "08b"), "forgot to add 1 after inverting"),
                (format(n, "08b"), "ignored the sign"), (format((256 - n - 2) % 256, "08b"), "inverted and subtracted 1")],
               [f"+{n} = {format(n, '08b')}", "Invert all bits and add 1.", f"Answer: {ans}"],
               {"n": n, "ans": ans})


_BOOL = [  # (original, simplified, plausible mistakes); notation: · AND, + OR, ' NOT
    ("X·Y + X·Y'", "X", ["Y", "X + Y", "X·Y"]),
    ("X + X·Y", "X", ["Y", "X·Y", "X + Y"]),
    ("(X + Y)·(X + Y')", "X", ["Y", "X·Y", "X + Y"]),
    ("X + X'·Y", "X + Y", ["X·Y", "Y", "X' + Y"]),
    ("X·(X' + Y)", "X·Y", ["X", "X + Y", "Y"]),
    ("(X·Y)'", "X' + Y'", ["X'·Y'", "X + Y", "X' + Y"]),
    ("(X + Y)'", "X'·Y'", ["X' + Y'", "X·Y", "X'·Y"]),
    ("X·Y + X'·Z + Y·Z", "X·Y + X'·Z", ["X·Y + Y·Z", "X'·Z + Y·Z", "X·Y + X'·Z + Y"]),
]


def bool_eval(expr: str, env: dict) -> bool:
    """Evaluate the display notation (· AND, + OR, ' NOT) by recursive descent."""
    toks = re.findall(r"[A-Z]|[()·+']", expr)
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def orx():
        v = andx()
        while peek() == "+":
            pos[0] += 1
            w = andx()
            v = v or w
        return v

    def andx():
        v = notx()
        while peek() == "·":
            pos[0] += 1
            w = notx()
            v = v and w
        return v

    def notx():
        t = peek()
        pos[0] += 1
        if t == "(":
            v = orx()
            pos[0] += 1
        else:
            v = env[t]
        while peek() == "'":
            pos[0] += 1
            v = not v
        return v
    return orx()


def _sub(expr, mp):
    return re.sub(r"[XYZ]", lambda m: mp[m.group(0)], expr)


def _same(e1, e2):
    vs = sorted(set(re.findall(r"[A-Z]", e1 + e2)))
    return all(bool_eval(e1, dict(zip(vs, bits))) == bool_eval(e2, dict(zip(vs, bits)))
               for bits in itertools.product((False, True), repeat=len(vs)))


@gen("boolean_simplify", "boolean algebra", "simplification", "logic gates", "digital logic", "de morgan", "karnaugh")
def g_bsimp(r):
    orig, simp, bad = r.choice(_BOOL)
    mp = dict(zip("XYZ", r.sample("ABCD", 3)))
    O, S = _sub(orig, mp), _sub(simp, mp)
    if not _same(O, S):
        raise _Retry
    ws = [(_sub(b, mp), "applied a rule incorrectly") for b in bad if not _same(O, _sub(b, mp))]
    return _mk(f"Which expression is equivalent to {O}?", S, ws,
               ["Apply the Boolean identities (absorption, complement, De Morgan).", f"{O} = {S}"],
               {"orig": O, "ans": S, "wrong": [w for w, _ in ws]})


@gen("kmap_minterms", "karnaugh map", "k-map", "minterm", "sum of products", "digital logic", "boolean")
def g_kmap(r):
    t = [r.choice(("A", "A'")) + "·" + r.choice(("B", "B'")) for _ in range(2)]
    c = r.choice(("C", "C'"))
    expr = f"{t[0]} + {t[1]}·{c}"
    ms = [i for i, bits in enumerate(itertools.product((False, True), repeat=3))
          if bool_eval(expr, dict(zip("ABC", bits)))]
    if not 2 <= len(ms) <= 6:
        raise _Retry

    def f(xs):
        return "Σm(" + ",".join(map(str, xs)) + ")"
    rev = sorted(int(format(m, "03b")[::-1], 2) for m in ms)
    comp = [i for i in range(8) if i not in ms]
    return _mk(f"List the minterms (A is the most significant bit) of F(A,B,C) = {expr}.", f(ms),
               [(f(rev), "treated C as the most significant bit"), (f(comp), "listed the maxterms instead"),
                (f(ms[:-1]), "missed a minterm"), (f(sorted(set(ms) | {comp[0]})), "included an extra minterm")],
               ["Evaluate F for A,B,C = 000..111.", f(ms)], {"expr": expr, "ans": f(ms)})


# ----------------------------------------------------------------- probability / stats
@gen("descriptive_stats", "mean", "median", "variance", "standard deviation", "statistics", "descriptive")
def g_stats(r):
    n = r.choice((5, 6))
    xs = [r.randint(1, 20) for _ in range(n)]
    kind = r.choice(("mean", "median", "popvar", "sampvar"))
    mean = Fraction(sum(xs), n)
    s = sorted(xs)
    med = Fraction(s[n // 2]) if n % 2 else Fraction(s[n // 2 - 1] + s[n // 2], 2)
    ss = sum((Fraction(x) - mean) ** 2 for x in xs)
    pv, sv = ss / n, ss / (n - 1)
    ans = {"mean": mean, "median": med, "popvar": pv, "sampvar": sv}[kind]
    name = {"mean": "mean", "median": "median", "popvar": "population variance", "sampvar": "sample variance"}[kind]
    w = [(fmt(med if kind == "mean" else mean), "gave the median" if kind == "mean" else "gave the mean instead"),
         (fmt(xs[n // 2]) if kind == "median" else fmt(sv if kind == "popvar" else pv),
          "took the middle value without sorting" if kind == "median" else "divided by n instead of n-1 (or the reverse)"),
         (fmt(mean * mean), "squared the mean"), (fmt(Fraction(sum(xs))), "forgot to divide by the count")]
    return _mk(f"For the data {xs}, find the {name}.", fmt(ans), w,
               ["Sort, sum, and use the definition.", f"{name} = {fmt(ans)}"],
               {"xs": xs, "kind": kind, "ans": fmt(ans)}, pad=True)


@gen("bayes", "bayes", "conditional probability", "posterior", "prior", "probability", "false positive")
def g_bayes(r):
    prior = r.choice((Fraction(1, 10), Fraction(1, 5), Fraction(1, 4), Fraction(1, 2)))
    sens = r.choice((Fraction(9, 10), Fraction(4, 5), Fraction(3, 4)))
    fp = r.choice((Fraction(1, 10), Fraction(1, 5), Fraction(1, 20)))
    joint = sens * prior
    ans = joint / (joint + fp * (1 - prior))
    return _mk(f"A condition affects {fmt(prior)} of people. A test is positive for {fmt(sens)} of people with it and for {fmt(fp)} of people without it. Given a positive test, what is the probability the person has the condition?",
               fmt(ans), [(fmt(sens), "confused P(positive | condition) with P(condition | positive)"),
                          (fmt(joint), "forgot to divide by P(positive)"),
                          (fmt(1 - ans), "gave the probability of not having it"),
                          (fmt(prior), "ignored the test result")],
               ["Bayes: P(D|+) = P(+|D)P(D) / (P(+|D)P(D) + P(+|not D)P(not D))", f"= {fmt(ans)}"],
               {"prior": fmt(prior), "sens": fmt(sens), "fp": fmt(fp), "ans": fmt(ans)}, pad=True)


@gen("binomial", "binomial distribution", "bernoulli", "trials", "probability", "success probability")
def g_binom(r):
    n, k = r.randint(4, 8), r.randint(1, 3)
    p = r.choice((Fraction(1, 2), Fraction(1, 3), Fraction(1, 4)))
    ans = math.comb(n, k) * p ** k * (1 - p) ** (n - k)
    cum = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
    return _mk(f"A trial succeeds with probability {fmt(p)}. In {n} independent trials, what is the probability of exactly {k} successes?",
               fmt(ans), [(fmt(p ** k * (1 - p) ** (n - k)), "forgot the binomial coefficient"),
                          (fmt(math.comb(n, k) * p ** k), "forgot the failure probabilities"),
                          (fmt(cum), "computed at most k successes"),
                          (fmt(math.comb(n, k) * p ** (n - k) * (1 - p) ** k), "swapped successes and failures")],
               [f"C({n},{k}) p^{k} (1-p)^{n-k} = {fmt(ans)}"], {"n": n, "k": k, "p": fmt(p), "ans": fmt(ans)})


@gen("expectation", "expected value", "expectation", "random variable", "probability distribution", "probability")
def g_expect(r):
    vals = sorted(r.sample(range(0, 12), 4))
    w = [r.randint(1, 4) for _ in vals]
    tot = sum(w)
    ps = [Fraction(x, tot) for x in w]
    ex = sum(v * p for v, p in zip(vals, ps))
    ex2 = sum(v * v * p for v, p in zip(vals, ps))
    tbl = ", ".join(f"P(X={v}) = {fmt(p)}" for v, p in zip(vals, ps))
    return _mk(f"A random variable has {tbl}. Find E[X].", fmt(ex),
               [(fmt(Fraction(sum(vals), 4)), "ignored the probabilities and averaged the values"),
                (fmt(ex2), "computed E[X^2] instead"),
                (fmt(vals[ps.index(max(ps))]), "gave the most likely value"),
                (fmt(vals[-1]), "gave the largest value")],
               ["E[X] = sum of value * probability", f"= {fmt(ex)}"],
               {"vals": vals, "ps": [fmt(p) for p in ps], "ans": fmt(ex)}, pad=True)


# ------------------------------------------------------------------------ databases
def closure(attrs, fds):
    res = set(attrs)
    changed = True
    while changed:
        changed = False
        for lhs, rhs in fds:
            if set(lhs) <= res and not set(rhs) <= res:
                res |= set(rhs)
                changed = True
    return res


def _rand_fds(r, attrs, n):
    fds = []
    for _ in range(n):
        lhs = r.sample(attrs, r.choice((1, 1, 2)))
        rhs = r.sample([a for a in attrs if a not in lhs], 1)
        fds.append(("".join(sorted(lhs)), "".join(rhs)))
    return fds


def _fdtxt(fds):
    return "; ".join(f"{l} -> {rr}" for l, rr in fds)


def _setf(s):
    return "{" + ", ".join(sorted(s)) + "}"


@gen("fd_closure", "functional dependency", "closure", "armstrong", "database", "relational", "normalization")
def g_fdclosure(r):
    attrs = list("ABCDEF")
    fds = _rand_fds(r, attrs, r.randint(3, 5))
    start = "".join(sorted(r.sample(attrs, r.choice((1, 2)))))
    cl = closure(start, fds)
    one = set(start)
    for lhs, rhs in fds:
        if set(lhs) <= set(start):
            one |= set(rhs)
    notin = [a for a in attrs if a not in cl]
    w = [(_setf(one), "stopped after one pass over the dependencies"),
         (_setf(set(start)), "returned the starting set only")]
    if notin:
        w.append((_setf(cl | {notin[0]}), "added an attribute that cannot be derived"))
    if len(cl) > len(start):
        extra = sorted(cl - set(start))
        w.append((_setf(cl - {extra[-1]}), "missed an attribute derived indirectly"))
    return _mk(f"Relation R(A,B,C,D,E,F) has dependencies {_fdtxt(fds)}. Compute the closure of {{{', '.join(start)}}}.",
               _setf(cl), w, ["Repeatedly add the right side of any dependency whose left side is inside the set."],
               {"fds": fds, "start": start, "ans": _setf(cl)})


def _keys(attrs, fds):
    allset = set(attrs)
    out = []
    for n in range(1, len(attrs) + 1):
        for c in itertools.combinations(attrs, n):
            if closure(c, fds) >= allset and not any(set(k) <= set(c) for k in out):
                out.append(c)
    return out


@gen("candidate_key", "candidate key", "superkey", "primary key", "database", "relational", "keys")
def g_ckey(r):
    attrs = list("ABCDE")
    fds = _rand_fds(r, attrs, r.randint(3, 4))
    keys = _keys(attrs, fds)
    if not keys:
        raise _Retry
    key = r.choice(keys)
    allsets = [c for n in range(1, 5) for c in itertools.combinations(attrs, n)]
    notkey = [c for c in allsets if c not in keys]
    supers = [c for c in notkey if closure(c, fds) >= set(attrs)]
    nonsup = [c for c in notkey if c not in supers]
    w = []
    if supers:
        w.append((_setf(r.choice(supers)), "chose a superkey that is not minimal"))
    r.shuffle(nonsup)
    w += [(_setf(c), "its closure does not reach every attribute") for c in nonsup[:3]]
    return _mk(f"Relation R(A,B,C,D,E) has dependencies {_fdtxt(fds)}. Which of these is a candidate key?",
               _setf(key), w, ["A candidate key is a minimal set whose closure is all attributes."],
               {"fds": fds, "ans": _setf(key)})


def nf_of(attrs, fds):
    keys = _keys(attrs, fds)
    prime = set("".join("".join(k) for k in keys))
    allset = set(attrs)

    def sup(x):
        return closure(x, fds) >= allset
    nontriv = [(l, rr) for l, rr in fds if not set(rr) <= set(l)]
    if all(sup(l) for l, _ in nontriv):
        return "BCNF"
    if all(sup(l) or set(rr) - set(l) <= prime for l, rr in nontriv):
        return "3NF"
    for k in keys:
        for n in range(1, len(k)):
            for sub in itertools.combinations(k, n):
                if any(a not in prime and a not in sub for a in closure(sub, fds)):
                    return "1NF"
    return "2NF"


@gen("normal_form", "normal form", "normalization", "bcnf", "3nf", "2nf", "database", "relational")
def g_nf(r):
    attrs = list("ABCDE")
    want = r.choice(("1NF", "2NF", "3NF", "BCNF"))
    fds = _rand_fds(r, attrs, 3)
    for _ in range(80):
        fds = _rand_fds(r, attrs, r.randint(2, 4))
        if nf_of(attrs, fds) == want:
            break
    ans = nf_of(attrs, fds)
    lab = {"1NF": "overlooked a partial dependency on part of a key",
           "2NF": "overlooked a transitive dependency",
           "3NF": "ignored that BCNF needs every determinant to be a superkey",
           "BCNF": "assumed a determinant that is not a superkey is allowed"}
    w = [(f, lab[f]) for f in ("1NF", "2NF", "3NF", "BCNF") if f != ans]
    return _mk(f"Relation R(A,B,C,D,E) has dependencies {_fdtxt(fds)}. What is the highest normal form among 1NF, 2NF, 3NF, BCNF that R satisfies?",
               ans, w, ["Find the candidate keys, then test partial, transitive, and non-superkey determinants."],
               {"fds": fds, "ans": ans})


# --------------------------------------------------------------------- data structures
def _bst(vals):
    root = None
    for v in vals:
        if root is None:
            root = [v, None, None]
            continue
        n = root
        while True:
            i = 1 if v < n[0] else 2
            if n[i] is None:
                n[i] = [v, None, None]
                break
            n = n[i]
    return root


def _trav(n, order):
    if n is None:
        return []
    a, b = _trav(n[1], order), _trav(n[2], order)
    return {"pre": [n[0]] + a + b, "in": a + [n[0]] + b, "post": a + b + [n[0]]}[order]


@gen("bst_traversal", "binary search tree", "bst", "tree traversal", "preorder", "inorder", "postorder", "data structures")
def g_bst(r):
    vals = r.sample(range(1, 60), 7)
    order = r.choice(("pre", "post"))
    tree = _bst(vals)
    ans = _trav(tree, order)
    other = "post" if order == "pre" else "pre"

    def j(x):
        return ", ".join(map(str, x))
    return _mk(f"Insert {j(vals)} (in this order) into an empty binary search tree. What is the {'preorder' if order == 'pre' else 'postorder'} traversal?",
               j(ans), [(j(sorted(vals)), "gave the inorder (sorted) traversal"),
                        (j(vals), "listed the insertion order"),
                        (j(_trav(tree, other)), "used the wrong traversal order"),
                        (j(_trav(tree, 'in')[::-1]), "read the tree right to left")],
               ["Build the tree by comparing with each node.", f"Traversal: {j(ans)}"],
               {"vals": vals, "order": order, "ans": j(ans)})


def _heap_build(vals, minheap=True):
    h = []
    for v in vals:
        h.append(v)
        i = len(h) - 1
        while i and ((h[(i - 1) // 2] > h[i]) if minheap else (h[(i - 1) // 2] < h[i])):
            h[(i - 1) // 2], h[i] = h[i], h[(i - 1) // 2]
            i = (i - 1) // 2
    return h


@gen("heap_insert", "heap", "priority queue", "min-heap", "heapify", "data structures", "sift")
def g_heap(r):
    vals = r.sample(range(1, 40), 6)
    h, mh = _heap_build(vals), _heap_build(vals, False)

    def j(x):
        return "[" + ", ".join(map(str, x)) + "]"
    return _mk(f"Insert {j(vals)} one at a time into an empty min-heap stored in an array. What is the array afterwards?",
               j(h), [(j(vals), "inserted without sifting up"), (j(sorted(vals)), "gave a fully sorted array"),
                      (j(mh), "built a max-heap instead of a min-heap"),
                      (j([min(vals)] + [v for v in vals if v != min(vals)]), "only moved the minimum to the root")],
               ["Insert at the end, then swap with the parent while smaller."], {"vals": vals, "ans": j(h)})


@gen("hash_chaining", "hash table", "hashing", "collision", "chaining", "load factor", "data structures")
def g_hash(r):
    m = r.randint(5, 8)
    keys = r.sample(range(10, 99), 8)
    cnt = [0] * m
    for k in keys:
        cnt[k % m] += 1
    ans = max(cnt)
    return _mk(f"Keys {keys} are inserted into a hash table with {m} buckets using h(k) = k mod {m}, with chaining. How many keys are in the longest chain?",
               ans, [(sum(1 for c in cnt if c), "counted the non-empty buckets"), (ans + 1, "off by one"),
                     (ans - 1, "off by one"), (math.ceil(8 / m), "used the average load factor")],
               ["Compute k mod m for each key and count per bucket.", f"Chain sizes: {cnt}"],
               {"keys": keys, "m": m, "ans": ans}, pad=True)


@gen("loop_complexity", "big-o", "time complexity", "algorithm analysis", "loops", "asymptotic", "complexity", "data structures")
def g_bigo(r):
    n = r.randint(6, 20)
    kind = r.choice(("tri", "tri1", "sq", "log"))
    if kind == "tri":
        code, ans = "for i in 0..n-1: for j in 0..i-1: count++", n * (n - 1) // 2
    elif kind == "tri1":
        code, ans = "for i in 0..n-1: for j in 0..i: count++", n * (n + 1) // 2
    elif kind == "sq":
        code, ans = "for i in 0..n-1: for j in 0..n-1: count++", n * n
    else:
        code, k, ans = "k = 1; while k < n: k = k * 2; count++", 1, 0
        while k < n:
            k *= 2
            ans += 1
    if kind == "log":
        w = [(ans + 1, "off by one"), (n, "treated the loop as linear"),
             (n // 2, "assumed k grows by 2 each time"), (ans - 1, "off by one")]
    else:
        w = [(n * (n - 1) // 2, "off by one in the inner loop bound"), (n * (n + 1) // 2, "off by one in the inner loop bound"),
             (n * n, "ignored that the inner loop depends on i"), (n, "counted only the outer loop")]
    return _mk(f"With n = {n}, how many times does count++ run in: {code}?", ans, w,
               ["Simulate the loops and count."], {"kind": kind, "n": n, "ans": ans}, pad=True)


@gen("stack_queue_trace", "stack", "queue", "lifo", "fifo", "push", "pop", "data structures")
def g_stack(r):
    is_stack = r.random() < 0.5
    items = r.sample(range(1, 30), 4)
    ops = [("in", items[0]), ("in", items[1]), ("out", None), ("in", items[2]), ("in", items[3]), ("out", None)]
    st, qu, outs = [], [], []
    for op, v in ops:
        if op == "in":
            st.append(v)
            qu.append(v)
        else:
            outs.append((st.pop(), qu.pop(0)))
    last_s, last_q = outs[-1]
    ans = last_s if is_stack else last_q
    other = last_q if is_stack else last_s
    nm, i_, o_ = ("stack", "push", "pop") if is_stack else ("queue", "enqueue", "dequeue")
    seq = ", ".join(f"{i_}({v})" if op == "in" else f"{o_}()" for op, v in ops)
    return _mk(f"Start with an empty {nm} and perform: {seq}. What does the last {o_}() return?", ans,
               [(other, "confused LIFO with FIFO"), (items[3], "gave the last item added"),
                (outs[0][0 if is_stack else 1], "gave the value of the first removal"),
                (items[0], "gave the first item added")], ["Trace each operation."],
               {"ops": ops, "stack": is_stack, "ans": ans}, pad=True)


# ---------------------------------------------------------------------------- networks
@gen("subnet_hosts", "subnet", "subnet mask", "cidr", "ip address", "usable hosts", "networks", "networking")
def g_hosts(r):
    p = r.randint(18, 29)
    ans = 2 ** (32 - p) - 2
    return _mk(f"How many usable host addresses does a /{p} IPv4 network have?", ans,
               [(2 ** (32 - p), "forgot the network and broadcast addresses"), (2 ** (32 - p) - 1, "removed only one reserved address"),
                (2 ** p - 2, "used the prefix length instead of the host bits"), (2 ** (32 - p) - 4, "removed too many addresses")],
               [f"Host bits = 32 - {p} = {32-p}; usable = 2^{32-p} - 2 = {ans}"], {"p": p, "ans": ans}, pad=True)


def _ip(n):
    return ".".join(str((n >> s) & 255) for s in (24, 16, 8, 0))


@gen("subnet_network_address", "network address", "subnet mask", "broadcast", "cidr", "ip address", "networks", "networking")
def g_netaddr(r):
    p = r.choice((20, 22, 25, 26, 27, 28))
    ip = (r.randint(1, 223) << 24) | (r.randint(0, 255) << 16) | (r.randint(0, 255) << 8) | r.randint(1, 254)
    mask = (0xFFFFFFFF << (32 - p)) & 0xFFFFFFFF
    net = ip & mask
    bc = net | (~mask & 0xFFFFFFFF)
    return _mk(f"What is the network address of host {_ip(ip)}/{p}?", _ip(net),
               [(_ip(bc), "gave the broadcast address"), (_ip(net + 1), "gave the first usable host"),
                (_ip(ip & 0xFFFFFF00), "masked at the octet boundary"),
                (_ip(ip & ((mask << 1) & 0xFFFFFFFF)), "used a mask one bit too long")],
               ["AND the address with the mask."], {"ip": _ip(ip), "p": p, "ans": _ip(net)})


@gen("transmission_delay", "transmission delay", "propagation delay", "latency", "bandwidth", "throughput", "networks", "packet")
def g_delay(r):
    R = r.choice((1, 2, 4, 5, 8, 10, 20, 25))
    L = r.randint(1, 12) * 125
    D = r.choice((200, 400, 1000, 2000))
    tx = Fraction(L * 8, R * 1000)
    pr = Fraction(D, 200)
    ans = tx + pr
    return _mk(f"A {L}-byte packet crosses a {R} Mbps link that is {D} km long. Signals travel at 200000 km/s. What is the total delay (transmission + propagation) in ms?",
               _dec(ans) + " ms", [(_dec(tx) + " ms", "left out the propagation delay"), (_dec(pr) + " ms", "left out the transmission delay"),
                                   (_dec(Fraction(L, R * 1000) + pr) + " ms", "treated bytes as bits"),
                                   (_dec(tx * 8 + pr) + " ms", "multiplied by 8 twice")],
               [f"tx = {L*8} bits / {R} Mbps = {_dec(tx)} ms", f"prop = {D} / 200000 s = {_dec(pr)} ms", f"total = {_dec(ans)} ms"],
               {"L": L, "R": R, "D": D, "ans": _dec(ans) + " ms"})


# --------------------------------------------------------------------------------- AI
def _graph(r):
    nodes = list("SABCDG")
    edges = {n: {} for n in nodes}
    for a, b in [("S", "A"), ("S", "B"), ("A", "C"), ("B", "C"), ("B", "D"), ("C", "G"), ("D", "G")]:
        w = r.randint(1, 6)
        edges[a][b] = w
        edges[b][a] = w
    return nodes, edges


def search_order(edges, h, mode):
    """Expansion order. Modes bfs, astar (g+h), greedy (h), ucs (g). Each node expanded once; ties alphabetical."""
    if mode == "bfs":
        order, q, seen = [], ["S"], {"S"}
        while q:
            n = q.pop(0)
            order.append(n)
            if n == "G":
                break
            for m in sorted(edges[n]):
                if m not in seen:
                    seen.add(m)
                    q.append(m)
        return order
    best, front, done, order = {"S": 0}, {"S"}, set(), []
    while front:
        def key(n):
            pri = best[n] if mode == "ucs" else h[n] if mode == "greedy" else best[n] + h[n]
            return (pri, n)
        n = min(front, key=key)
        front.discard(n)
        done.add(n)
        order.append(n)
        if n == "G":
            break
        for m, w in edges[n].items():
            if m in done:
                continue
            g = best[n] + w
            if m not in best or g < best[m]:
                best[m] = g
            front.add(m)
    return order


@gen("astar_order", "a*", "heuristic search", "informed search", "best-first", "bfs", "breadth-first", "artificial intelligence", "search")
def g_astar(r):
    nodes, edges = _graph(r)
    h = {n: r.randint(0, 6) for n in nodes}
    h["G"] = 0

    def j(x):
        return ", ".join(x)
    ans = search_order(edges, h, "astar")
    es = "; ".join(f"{a}-{b}:{w}" for a in nodes for b, w in sorted(edges[a].items()) if a < b)
    hs = ", ".join(f"h({n})={h[n]}" for n in nodes)
    return _mk(f"Edges (cost): {es}. Heuristic: {hs}. Start S, goal G. A* expands the node with the lowest f = g + h, where g is the cheapest cost found so far; each node is expanded once and ties are broken alphabetically. In what order are nodes expanded, up to and including G?",
               j(ans), [(j(search_order(edges, h, "greedy")), "used only h (greedy best-first)"),
                        (j(search_order(edges, h, "ucs")), "used only g (uniform cost)"),
                        (j(search_order(edges, h, "bfs")), "ignored costs (breadth-first)")],
               ["Track g and f for each frontier node and expand the smallest f."],
               {"edges": edges, "h": h, "ans": j(ans)})


@gen("minimax", "minimax", "adversarial search", "game tree", "alpha-beta", "artificial intelligence", "game")
def g_minimax(r):
    leaves = [[r.randint(1, 12) for _ in range(3)] for _ in range(3)]
    mins = [min(x) for x in leaves]
    ans = max(mins)
    maxs = [max(x) for x in leaves]
    return _mk(f"A game tree has a MAX root with three MIN children whose leaf values are {leaves}. What is the minimax value of the root?",
               ans, [(min(maxs), "swapped the MAX and MIN levels"), (max(max(x) for x in leaves), "took the largest leaf"),
                     (min(min(x) for x in leaves), "took the smallest leaf"),
                     (sorted(mins)[1], "took the middle MIN value")],
               [f"MIN values: {mins}; MAX picks {ans}."], {"leaves": leaves, "ans": ans}, pad=True)


@gen("confusion_metrics", "precision", "recall", "f1", "accuracy", "confusion matrix", "evaluation", "machine learning", "classification")
def g_conf(r):
    tp, fp, fn, tn = (r.randint(2, 40) for _ in range(4))
    which = r.choice(("precision", "recall", "accuracy", "F1 score"))
    P, R = Fraction(tp, tp + fp), Fraction(tp, tp + fn)
    acc = Fraction(tp + tn, tp + fp + fn + tn)
    val = {"precision": P, "recall": R, "accuracy": acc, "F1 score": Fraction(2 * tp, 2 * tp + fp + fn)}[which]
    w = [(fmt(R if which == "precision" else P), "swapped precision and recall" if which in ("precision", "recall") else "gave precision"),
         (fmt(acc if which != "accuracy" else R), "used accuracy instead" if which != "accuracy" else "gave recall"),
         (fmt((P + R) / 2) if which == "F1 score" else fmt(Fraction(tp, tp + fp + fn + tn)),
          "averaged precision and recall instead of the harmonic mean" if which == "F1 score" else "divided by all samples"),
         (fmt(Fraction(tn, tn + fp)), "gave specificity")]
    return _mk(f"A classifier has TP = {tp}, FP = {fp}, FN = {fn}, TN = {tn}. What is its {which}?", fmt(val), w,
               ["Use the definition from the confusion matrix."], {"c": [tp, fp, fn, tn], "which": which, "ans": fmt(val)})


# ---------------------------------------------------------------------------- security
def _shift(text, k):
    return "".join(chr((ord(c) - 65 + k) % 26 + 65) for c in text)


_WORDS = ["NETWORK", "SECURITY", "PACKET", "CIPHER", "ROUTER", "BINARY", "KERNEL", "SOCKET", "STUDENT", "SYSTEM", "MATRIX", "GRAPH"]


@gen("caesar", "caesar cipher", "substitution cipher", "classical cryptography", "encryption", "cipher", "security")
def g_caesar(r):
    w, k = r.choice(_WORDS), r.randint(2, 12)
    ans = _shift(w, k)
    return _mk(f"Encrypt {w} with a Caesar cipher using shift {k}.", ans,
               [(_shift(w, -k), "shifted in the wrong direction (decrypted)"), (_shift(w, k + 1), "off by one in the shift"),
                (_shift(w, k - 1), "off by one in the shift"),
                ("".join(chr((ord(c) - 65 + k) % 25 + 65) for c in w), "wrapped around with 25 instead of 26")],
               [f"Add {k} to each letter, wrapping past Z."], {"w": w, "k": k, "ans": ans})


@gen("vigenere", "vigenere", "polyalphabetic", "keyword cipher", "classical cryptography", "encryption", "security")
def g_vig(r):
    w, key = r.choice(_WORDS)[:6], r.choice(("KEY", "AB", "SUN", "LOCK"))

    def sh(t, f):
        return "".join(chr((ord(c) - 65 + f(ord(key[i % len(key)]) - 65)) % 26 + 65) for i, c in enumerate(t))
    ans = sh(w, lambda s: s)
    return _mk(f"Encrypt {w} with the Vigenere cipher using key {key} (A = 0).", ans,
               [(sh(w, lambda s: -s), "subtracted the key (decrypted)"), (sh(w, lambda s: s + 1), "used A = 1 instead of A = 0"),
                (_shift(w, ord(key[0]) - 65), "used only the first key letter"),
                ("".join(chr((ord(c) - 65 + ord(key[0]) - 65 + i) % 26 + 65) for i, c in enumerate(w)), "advanced the key every letter")],
               ["Shift each letter by the matching key letter, repeating the key."], {"w": w, "key": key, "ans": ans})


@gen("rsa_private_exponent", "rsa", "public key", "modular inverse", "private key", "asymmetric", "cryptography", "security")
def g_rsad(r):
    p, q = r.choice([(3, 11), (5, 11), (5, 13), (7, 11), (7, 13), (3, 17)])
    phi = (p - 1) * (q - 1)
    e = r.choice([x for x in range(3, phi) if math.gcd(x, phi) == 1])
    d = pow(e, -1, phi)
    wr = []
    if math.gcd(e, p * q) == 1:
        wr.append((pow(e, -1, p * q), "used n instead of phi(n)"))
    wr += [(e, "reused the public exponent"), (phi - d, "negated the inverse")]
    s = (p - 1) + (q - 1)
    if math.gcd(e, s) == 1:
        wr.append((pow(e, -1, s), "computed phi(n) as (p-1)+(q-1)"))
    return _mk(f"In RSA, p = {p}, q = {q}, and the public exponent is e = {e}. What is the private exponent d (0 < d < phi(n))?", d, wr,
               [f"n = {p*q}, phi = {phi}", f"d = e^-1 mod phi = {d}"], {"p": p, "q": q, "e": e, "ans": d}, pad=True)


@gen("rsa_encrypt", "rsa", "encryption", "public key", "modular exponentiation", "cryptography", "security")
def g_rsae(r):
    p, q = r.choice([(3, 11), (5, 11), (5, 13), (7, 11)])
    n, phi = p * q, (p - 1) * (q - 1)
    e = r.choice([x for x in range(3, 8) if math.gcd(x, phi) == 1])
    m = r.randint(2, n - 1)
    ans = pow(m, e, n)
    return _mk(f"In RSA with n = {n} and public exponent e = {e}, encrypt the message m = {m}.", ans,
               [((m * e) % n, "multiplied instead of exponentiating"), (pow(m, e, phi), "reduced modulo phi(n) instead of n"),
                (pow(m, e - 1, n), "used one fewer factor"), ((m + e) % n, "added instead of exponentiating")],
               [f"c = m^e mod n = {m}^{e} mod {n} = {ans}"], {"n": n, "e": e, "m": m, "ans": ans}, pad=True)


# ------------------------------------------------------------------------------- OOP
@gen("oop_static_trace", "class", "object", "static", "instance variable", "method", "oop", "object-oriented", "java", "c++")
def g_oop(r):
    inc = [r.randint(1, 9) for _ in range(4)]
    who = [r.choice("ab") for _ in range(4)]
    bal, total = {"a": 0, "b": 0}, 0
    for w, x in zip(who, inc):
        bal[w] += x
        total += x
    ask = r.choice(("a.balance", "b.balance", "Account.total"))
    ans = {"a.balance": bal["a"], "b.balance": bal["b"], "Account.total": total}[ask]
    code = ("class Account { int balance = 0; static int total = 0; "
            "void deposit(int x) { balance += x; total += x; } }  "
            "Account a = new Account(); Account b = new Account();  "
            + " ".join(f"{w}.deposit({x});" for w, x in zip(who, inc)))
    other = {"a.balance": bal["b"], "b.balance": bal["a"], "Account.total": bal["a"]}[ask]
    return _mk(f"Given: {code}  What is the value of {ask}?", ans,
               [(total if ask != "Account.total" else bal["a"],
                 "read the shared static total instead of this object's field" if ask != "Account.total" else "treated the static field as per-object"),
                (other, "looked at the other object"), (ans - inc[-1], "ignored the last call")],
               ["Instance fields belong to each object; static fields are shared by all objects."],
               {"who": who, "inc": inc, "ask": ask, "ans": ans}, pad=True)


# ---------------------------------------------------------------------------- driver
def make(name: str, seed: int) -> dict:
    spec = GENERATORS[name]
    for attempt in range(40):
        r = random.Random(f"{name}:{seed}:{attempt}")
        try:
            p = spec["fn"](r)
            break
        except _Retry:
            continue
    else:
        raise RuntimeError(f"generator {name} produced no valid problem for seed {seed}")
    opts = [(p["ans"], None)] + [(v, lab) for v, lab in p["wrongs"]]
    r.shuffle(opts)
    texts = [o[0] for o in opts]
    return {"id": hashlib.sha1(f"{name}:{seed}".encode()).hexdigest()[:12], "kind": "computed",
            "generator": name, "question": p["q"], "options": texts, "answer": texts.index(p["ans"]),
            "explanation": "\n".join(p["steps"]), "misconceptions": [o[1] for o in opts],
            "topic_terms": spec["terms"], "meta": p["meta"], "difficulty": "medium",
            "passage_id": None, "evidence": "", "file": "", "where": "", "checks": {"computed": True}}


def count_word(blob: str, term: str) -> int:
    """Whole-word occurrences. Plain scanning: 60 times faster than a regex
    with a lookbehind over a whole course's text."""
    n, at, size = 0, blob.find(term), len(term)
    while at >= 0:
        end = at + size
        if not (at and "a" <= blob[at - 1] <= "z") and not (
                end < len(blob) and "a" <= blob[end] <= "z"):
            n += 1
        at = blob.find(term, at + 1)
    return n


def match(course_terms, embed=None, k: int = 12, min_score: float = 0.9) -> list:
    """Rank generators for a course. A short list of terms counts each term once; one long text
    (a whole course) counts word-bounded occurrences, so a stray word never selects a generator."""
    terms = [t.lower() for t in course_terms if t]
    blob_mode = len(terms) == 1 and len(terms[0]) > 200
    blob = terms[0] if blob_mode else " ".join(terms)
    vec = None
    if embed is not None and terms and not blob_mode:
        import numpy as np
        vec = np.asarray(embed(blob), dtype=float)
    scored = []
    for name, spec in GENERATORS.items():
        s, hits = 0.0, 0
        for t in spec["terms"]:
            if blob_mode:
                c = count_word(blob, t)
                s += min(1.0, c / 8.0)
                hits += c >= 2
            elif any(t == x or t in x for x in terms if len(x) > 3):
                s += 1.0
                hits += 1
        if blob_mode and hits < min(4, math.ceil(len(spec["terms"]) / 2)):
            continue
        if vec is not None and s > 0:
            import numpy as np
            v = np.asarray(embed(" ".join(spec["terms"])), dtype=float)
            s += float(v @ vec) / ((np.linalg.norm(v) * np.linalg.norm(vec)) or 1.0)
        if s >= min_score:
            scored.append((s, name))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [n for _, n in scored[:k]]
