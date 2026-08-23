"""Learning analytics & knowledge evolution (DESIGN_V2 F14): model how the
user's knowledge of each topic changes over time, not just store scores.

The centerpiece is **Bayesian Knowledge Tracing (BKT)** fit from scratch. BKT is
a two-state HMM per topic — hidden state known/unknown — with four parameters:

    P(L0)  initial probability the topic is already known
    P(T)   transition: an unknown topic becomes known after a study opportunity
    P(S)   slip: knowing it but answering wrong
    P(G)   guess: not knowing it but answering right

Given the observation sequence (correct/incorrect per attempt, in time order,
from F6's merged quiz + review stream), the forward update gives a principled
P(known) trajectory — a knowledge-probability curve, not raw accuracy. The
parameters are fit by **Baum-Welch EM** over the user's own history.

Everything here is from scratch (the graded AI artifact): the forward/backward
passes, the EM re-estimation, the logistic learning-curve fit by gradient
descent, the Fenwick tree for O(log n) range aggregates over the timeline, and
the next-answer-prediction metric that scores BKT against F6's EWMA baseline.

Read-only over personal data; the Engine is never involved.
"""

from __future__ import annotations

import math

from .scheduler import EWMA_LAMBDA, topic_observations

# BKT is single-user here: one short observation sequence per topic. Fitting
# four parameters on a handful of points is unstable, so per-topic EM only runs
# with enough evidence; below this we fall back to parameters pooled across the
# whole course, and below any evidence at all to sensible defaults.
MIN_OBS_FOR_TOPIC_FIT = 20
CORRECT_THRESHOLD = 0.5        # quiz `quality` (fraction correct) -> binary

# Standard BKT priors (Corbett & Anderson-ish); also the cold-start fallback.
DEFAULT_PARAMS = {"p_l0": 0.3, "p_t": 0.1, "p_s": 0.1, "p_g": 0.2}

# Identifiability caps: a model that "slips" or "guesses" more than half the
# time has swapped the meaning of its hidden state. Clamp S,G below 0.5 (the
# classic BKT constraint) so EM can't converge to the degenerate mirror image.
MAX_SLIP = 0.4
MAX_GUESS = 0.4
_EPS = 1e-9


class BKTError(Exception):
    pass


# ---------------------------------------------------------------------------
# Forward inference (the P(known) trajectory)
# ---------------------------------------------------------------------------

def predict_correct(p_known: float, params: dict) -> float:
    """P(next answer correct) = P(known)·(1−slip) + P(unknown)·guess."""
    return p_known * (1.0 - params["p_s"]) + (1.0 - p_known) * params["p_g"]


def posterior_known(p_known: float, correct: bool, params: dict) -> float:
    """Bayes update of P(known) given one observation, before the learning
    transition is applied."""
    s, g = params["p_s"], params["p_g"]
    if correct:
        num = p_known * (1.0 - s)
        den = num + (1.0 - p_known) * g
    else:
        num = p_known * s
        den = num + (1.0 - p_known) * (1.0 - g)
    return num / den if den > _EPS else p_known


def apply_learning(p_known_post: float, params: dict) -> float:
    """Transition: an unknown topic may become known (classic BKT has no
    forgetting; F6's retention curve is the complementary side)."""
    return p_known_post + (1.0 - p_known_post) * params["p_t"]


# ---------------------------------------------------------------------------
# Partial credit (Wang & Heffernan, AIED 2013): continuous quality in [0,1]
# instead of binary correct/incorrect. Quiz marks carry fraction-correct
# information that hard binarization throws away; the graded likelihood
# interpolates between the classic slip/guess extremes.
# ---------------------------------------------------------------------------

def partial_credit_likelihoods(quality: float, params: dict) -> tuple:
    """L(q|known), L(q|unknown) for a graded response.

    q = 1 reduces exactly to the binary-correct likelihoods (1-s, g);
    q = 0 to binary-incorrect (s, 1-g); monotone in between."""
    q = min(1.0, max(0.0, float(quality)))
    s, g = params["p_s"], params["p_g"]
    lik_known = (1.0 - s) * q + s * (1.0 - q)
    lik_unknown = g * q + (1.0 - g) * (1.0 - q)
    return lik_known, lik_unknown


def posterior_known_partial(p_known: float, quality: float, params: dict) -> float:
    """Bayes update of P(known) given one GRADED observation in [0, 1]."""
    lik_known, lik_unknown = partial_credit_likelihoods(quality, params)
    num = p_known * lik_known
    den = num + (1.0 - p_known) * lik_unknown
    return num / den if den > _EPS else p_known


def forward_trajectory_partial(qualities: list, params: dict) -> dict:
    """forward_trajectory over graded observations (each in [0, 1])."""
    pre, post = [], []
    p = params["p_l0"]
    for quality in qualities:
        pre.append(p)
        updated = apply_learning(
            posterior_known_partial(p, quality, params), params)
        post.append(updated)
        p = updated
    return {"pre": pre, "post": post, "p_known": p}


def forward_trajectory(observations: list, params: dict) -> dict:
    """Walk the observation sequence. Returns:
      - `pre`:  P(known) *before* each observation (the honest predictor, since
                the answer isn't known yet) — used for next-answer prediction;
      - `post`: P(known) *after* each observation's evidence + learning step —
                the growth curve;
      - `p_known`: the final P(known) after the whole sequence.
    `observations` is a list of bools (True = correct).
    """
    pre, post = [], []
    p = params["p_l0"]
    for correct in observations:
        pre.append(p)
        updated = apply_learning(posterior_known(p, correct, params), params)
        post.append(updated)
        p = updated
    return {"pre": pre, "post": post, "p_known": p}


# ---------------------------------------------------------------------------
# Baum-Welch EM (fit the four parameters from scratch)
# ---------------------------------------------------------------------------

def _emission(state_known: bool, correct: bool, params: dict) -> float:
    if state_known:
        return (1.0 - params["p_s"]) if correct else params["p_s"]
    return params["p_g"] if correct else (1.0 - params["p_g"])


def _forward_backward(seq: list, params: dict):
    """Scaled forward/backward for one sequence. States: 0 unknown, 1 known.
    Returns (gamma, xi, loglik) where gamma[t] = [P(unknown), P(known)] and
    xi[t] = 2x2 expected transition mass between t and t+1."""
    n = len(seq)
    t_ = params["p_t"]
    # Transition: unknown->{unknown,known} = {1-T, T}; known is absorbing.
    A = [[1.0 - t_, t_], [0.0, 1.0]]
    pi = [1.0 - params["p_l0"], params["p_l0"]]

    alpha = [[0.0, 0.0] for _ in range(n)]
    scale = [0.0] * n
    for i in (0, 1):
        alpha[0][i] = pi[i] * _emission(i == 1, seq[0], params)
    scale[0] = sum(alpha[0]) or _EPS
    alpha[0] = [a / scale[0] for a in alpha[0]]
    for t in range(1, n):
        for j in (0, 1):
            s = sum(alpha[t - 1][i] * A[i][j] for i in (0, 1))
            alpha[t][j] = s * _emission(j == 1, seq[t], params)
        scale[t] = sum(alpha[t]) or _EPS
        alpha[t] = [a / scale[t] for a in alpha[t]]

    beta = [[0.0, 0.0] for _ in range(n)]
    beta[n - 1] = [1.0, 1.0]
    for t in range(n - 2, -1, -1):
        for i in (0, 1):
            beta[t][i] = sum(
                A[i][j] * _emission(j == 1, seq[t + 1], params) * beta[t + 1][j]
                for j in (0, 1)) / scale[t + 1]

    gamma = [[0.0, 0.0] for _ in range(n)]
    for t in range(n):
        g = [alpha[t][i] * beta[t][i] for i in (0, 1)]
        z = sum(g) or _EPS
        gamma[t] = [x / z for x in g]

    xi = []
    for t in range(n - 1):
        m = [[0.0, 0.0], [0.0, 0.0]]
        z = 0.0
        for i in (0, 1):
            for j in (0, 1):
                m[i][j] = (alpha[t][i] * A[i][j] *
                           _emission(j == 1, seq[t + 1], params) *
                           beta[t + 1][j])
                z += m[i][j]
        z = z or _EPS
        xi.append([[m[i][j] / z for j in (0, 1)] for i in (0, 1)])

    loglik = sum(math.log(s) for s in scale if s > 0)
    return gamma, xi, loglik


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def baum_welch(sequences: list, iterations: int = 50,
               start: dict | None = None, tol: float = 1e-5) -> dict:
    """Fit BKT parameters by EM over one or more observation sequences (each a
    list of bools). Multiple sequences (e.g. all topics pooled) share one
    parameter set. Returns fitted params; S,G clamped for identifiability."""
    sequences = [s for s in sequences if s]
    if not sequences:
        return dict(DEFAULT_PARAMS)
    params = dict(start or DEFAULT_PARAMS)
    prev_ll = None
    for _ in range(iterations):
        # E-step accumulators.
        l0_num = 0.0
        n_seq = 0
        t_num = t_den = 0.0            # P(T) = trans mass unknown->known / mass unknown
        g_num = g_den = 0.0            # P(G) = P(correct|unknown)
        s_num = s_den = 0.0            # P(S) = P(incorrect|known)
        total_ll = 0.0
        for seq in sequences:
            gamma, xi, ll = _forward_backward(seq, params)
            total_ll += ll
            l0_num += gamma[0][1]
            n_seq += 1
            for t in range(len(seq)):
                unknown, known = gamma[t][0], gamma[t][1]
                g_den += unknown
                s_den += known
                if seq[t]:
                    g_num += unknown          # correct while unknown -> guess
                else:
                    s_num += known            # incorrect while known -> slip
            for t in range(len(seq) - 1):
                t_den += gamma[t][0]          # mass in unknown at t
                t_num += xi[t][0][1]          # unknown -> known transitions
        # M-step (structural zeros for known->unknown are never re-estimated).
        params = {
            "p_l0": _clamp(l0_num / n_seq, _EPS, 1.0 - _EPS),
            "p_t": _clamp(t_num / t_den if t_den > _EPS else params["p_t"],
                          _EPS, 1.0 - _EPS),
            "p_g": _clamp(g_num / g_den if g_den > _EPS else params["p_g"],
                          _EPS, MAX_GUESS),
            "p_s": _clamp(s_num / s_den if s_den > _EPS else params["p_s"],
                          _EPS, MAX_SLIP),
        }
        if prev_ll is not None and abs(total_ll - prev_ll) < tol:
            break
        prev_ll = total_ll
    return params


# ---------------------------------------------------------------------------
# Next-answer prediction metric (from scratch) — BKT vs. EWMA baseline
# ---------------------------------------------------------------------------

def next_answer_accuracy(observations: list, params: dict) -> float:
    """Predict each answer from the P(known) *before* it is seen (threshold
    0.5), score against the truth. The honest evaluation of a learning model:
    can it predict the next attempt? Needs >=1 observation."""
    if not observations:
        raise BKTError("next_answer_accuracy needs at least one observation")
    traj = forward_trajectory(observations, params)
    hits = 0
    for correct, p_known in zip(observations, traj["pre"]):
        predicted_correct = predict_correct(p_known, params) >= 0.5
        hits += int(predicted_correct == correct)
    return hits / len(observations)


def ewma_next_answer_accuracy(observations: list,
                              lam: float = EWMA_LAMBDA) -> float:
    """Baseline: F6's sequential EWMA of correctness predicts the next answer
    (predict correct when the running mastery is >= 0.5). Cold start predicts
    from a 0.5 prior. Same prequential protocol as the BKT metric."""
    if not observations:
        raise BKTError("ewma_next_answer_accuracy needs at least one observation")
    mastery = None
    hits = 0
    for correct in observations:
        prior = 0.5 if mastery is None else mastery
        hits += int((prior >= 0.5) == correct)
        obs = 1.0 if correct else 0.0
        mastery = obs if mastery is None else lam * obs + (1 - lam) * mastery
    return hits / len(observations)


# ---------------------------------------------------------------------------
# Logistic learning-curve fit (personal learning rate), from scratch
# ---------------------------------------------------------------------------

def logistic_curve_fit(mastery_series: list, iterations: int = 500,
                       lr: float = 0.5):
    """Fit M(t) = 1/(1+e^{−k(t−t0)}) to a P(known) trajectory by gradient
    descent on squared error. `k` is the personal learning rate for the topic;
    `t0` the inflection (when it "clicked"). Returns (k, t0). Needs >=3 points.
    """
    if len(mastery_series) < 3:
        raise BKTError("logistic_curve_fit needs at least 3 points")
    n = len(mastery_series)
    xs = list(range(n))
    # Normalize x to [-1, 1] for stable gradients, then rescale k/t0 back.
    span = (n - 1) / 2.0 or 1.0
    xn = [(x - span) / span for x in xs]
    k, t0 = 1.0, 0.0
    for _ in range(iterations):
        gk = gt = 0.0
        for x, y in zip(xn, mastery_series):
            z = k * (x - t0)
            p = 1.0 / (1.0 + math.exp(-_clamp(z, -30, 30)))
            err = p - y
            dp = p * (1.0 - p)
            gk += err * dp * (x - t0)
            gt += err * dp * (-k)
        k -= lr * gk / n
        t0 -= lr * gt / n
    return k / span, t0 * span + span


# ---------------------------------------------------------------------------
# Fenwick (binary-indexed) tree — O(log n) range aggregates over the timeline
# ---------------------------------------------------------------------------

class Fenwick:
    """From-scratch Fenwick tree for prefix/range sums. The honest home for a
    tree here: it answers "how many correct answers / how much mastery mass in
    weeks a..b" in O(log n) without rescanning the event log (DESIGN_V2 §12)."""

    def __init__(self, n: int):
        self.n = n
        self.tree = [0.0] * (n + 1)

    def update(self, i: int, delta: float) -> None:
        """Add `delta` at 0-based index i."""
        i += 1
        while i <= self.n:
            self.tree[i] += delta
            i += i & (-i)

    def prefix(self, i: int) -> float:
        """Sum over [0, i) (0-based, exclusive) — i in [0, n]."""
        s = 0.0
        while i > 0:
            s += self.tree[i]
            i -= i & (-i)
        return s

    def range_sum(self, lo: int, hi: int) -> float:
        """Sum over the half-open window [lo, hi)."""
        if lo < 0:
            lo = 0
        if hi > self.n:
            hi = self.n
        if hi <= lo:
            return 0.0
        return self.prefix(hi) - self.prefix(lo)


def build_event_fenwick(observations: list):
    """A Fenwick over the correctness timeline (1.0 per correct answer). Enables
    windowed counts like "correct answers in attempts 3..9" in O(log n)."""
    fw = Fenwick(len(observations))
    for i, correct in enumerate(observations):
        if correct:
            fw.update(i, 1.0)
    return fw


# ---------------------------------------------------------------------------
# Per-course knowledge state (the analytics the CLI/GUI renders)
# ---------------------------------------------------------------------------

def _binarize(obs_pairs: list) -> list:
    """[(ts, quality)] -> [bool] in the given (already chronological) order."""
    return [q >= CORRECT_THRESHOLD for _, q in obs_pairs]


def fit_course_params(course: str, data_dir: str = "data") -> dict:
    """Pooled BKT parameters over every topic's observations for the course —
    the stable fallback when a single topic lacks evidence to fit its own.

    Real-data guard: EM on a handful of observations overfits to degenerate
    near-deterministic parameters (a lone correct answer becoming P(known)=1.00
    was the tell). So the pooled fit itself needs a floor of total evidence;
    below it, sensible defaults beat a confident-but-meaningless fit.
    """
    obs = topic_observations(course, data_dir)
    sequences = [_binarize(pairs) for pairs in obs.values() if pairs]
    total_obs = sum(len(s) for s in sequences)
    if total_obs < MIN_OBS_FOR_TOPIC_FIT:
        return dict(DEFAULT_PARAMS)
    return baum_welch(sequences)


def knowledge_state(course: str, data_dir: str = "data",
                    partial_credit: bool = False) -> dict:
    """Per topic: fitted params (own / pooled / default), the P(known)
    trajectory, current knowledge probability, star rating, and the BKT-vs-EWMA
    next-answer comparison. Only topics with observations appear.

    `partial_credit=True` keeps quiz quality as graded evidence in [0, 1]
    (Wang & Heffernan 2013) instead of binarizing at CORRECT_THRESHOLD —
    a 7/10 and a 10/10 stop counting as identical answers. Parameters are
    still fit on the binary sequence (EM over soft evidence is future work);
    only the forward pass consumes the graded values.
    """
    obs = topic_observations(course, data_dir)
    pooled = fit_course_params(course, data_dir)
    state: dict = {}
    for topic, pairs in obs.items():
        seq = _binarize(pairs)
        if not seq:
            continue
        if len(seq) >= MIN_OBS_FOR_TOPIC_FIT:
            params, source = baum_welch([seq], start=pooled), "fitted"
        elif pooled != DEFAULT_PARAMS:
            params, source = pooled, "pooled"
        else:
            params, source = dict(DEFAULT_PARAMS), "default"
        traj = (forward_trajectory_partial([q for _, q in pairs], params)
                if partial_credit else forward_trajectory(seq, params))
        state[topic] = {
            "params": params,
            "param_source": source,
            "samples": len(seq),
            "p_known": traj["p_known"],
            "trajectory": traj["post"],
            "stars": int(round(traj["p_known"] * 5)),
            "bkt_accuracy": next_answer_accuracy(seq, params),
            "ewma_accuracy": ewma_next_answer_accuracy(seq),
        }
    return state


def strengths_and_weaknesses(state: dict, n: int = 3):
    """Top-n strengths and bottom-n weak areas by current P(known), never
    overlapping — with few topics, n shrinks so a topic can't be both a
    strength and a weakness."""
    ranked = sorted(state.items(), key=lambda kv: -kv[1]["p_known"])
    if not ranked:
        return [], []
    n = min(n, max(1, len(ranked) // 2))
    return ranked[:n], list(reversed(ranked[-n:]))


def format_stats(course: str, state: dict) -> str:
    if not state:
        return (f"No learning history for {course} yet — record quiz marks "
                f"(`brain add-quiz`) or reviews (`brain review`) first.")
    lines = [f"Learning analytics — {course}  ({len(state)} topic(s) with history)",
             ""]
    strong, weak = strengths_and_weaknesses(state)
    lines.append("Strengths:")
    for topic, s in strong:
        lines.append(f"  {'*' * s['stars']:<5} {topic}  "
                     f"(P(known)={s['p_known']:.2f}, n={s['samples']})")
    lines.append("Weak areas:")
    for topic, s in weak:
        lines.append(f"  {'*' * s['stars']:<5} {topic}  "
                     f"(P(known)={s['p_known']:.2f}, n={s['samples']})")
    lines.append("")
    lines.append("Next-answer prediction (BKT vs. EWMA baseline):")
    for topic, s in sorted(state.items()):
        lines.append(f"  {topic:<24} BKT {s['bkt_accuracy']:.2f}  "
                     f"EWMA {s['ewma_accuracy']:.2f}  "
                     f"[{s['param_source']}, n={s['samples']}]")
    return "\n".join(lines)
