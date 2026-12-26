"""Which sets of factors to manipulate together, and in how few experiments."""

import itertools
from dataclasses import dataclass
from math import ceil, log2

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .graph import ancestors, essential, meek, members, undirected


@dataclass
class Plan:
    targets: list[tuple[int, ...]]  # one experiment each: the factors set by the experimenter
    optimal: bool  # proven to be the cheapest
    cost: float

    def table(self, names) -> str:
        w = max(map(len, names))
        head = " " * (w + 2) + " ".join(f"{i + 1:>2}" for i in range(len(self.targets)))
        rows = [f"{n:<{w}}  " + " ".join(" x" if i in t else " ." for t in self.targets)
                for i, n in enumerate(names)]  # fmt: skip
        return "\n".join([head, *rows])


def demands(G, orient=True, pairs=(), total=(), direct=()):
    """The questions as (must be manipulated, must be left alone), any of the listed options.

    orient: the direction of every open edge, assuming no hidden common causes.
    pairs: (a, y) an experiment sets a and not y. If it does for all ordered pairs, all direct
    effects of a linear system can be computed, also with hidden common causes: `fit_linear`.
    total: (a, y) the total effect of a on y: no variable between them may be set.
    direct: (a, mediators, y) the effect of a on y that does not pass through the mediators.
    The last two hold with hidden common causes and without linearity.
    """
    out = []
    if orient:
        out += [[({a}, {b}), ({b}, {a})] for a, b in undirected(meek(G))]
    out += [[({a}, {y})] for a, y in pairs]
    if total:
        R = ancestors(meek(G))  # along arrows and open edges: what may lie downstream
        between = lambda a, y: {m for m in range(len(G)) if m not in (a, y) and R[a, m] and R[m, y]}  # noqa: E731
        out += [[({a}, {y} | between(a, y))] for a, y in total]
    out += [[({a, *m}, {y})] for a, m, y in direct]
    return out


def answers(target, demand) -> bool:
    t = set(target)
    return any(yes <= t and not (no & t) for yes, no in demand)


def minimal_batch(
    G, most=None, fixed=(), cost=None, orient=True, pairs=(), total=(), direct=(), seconds=60
) -> Plan:
    """The fewest experiments that answer all questions, whatever the true graph is.

    G: what is known. Either `with_order` (every pair may be joined) or an essential graph, in
    which all colliders are already oriented: a - c - b without an edge a - b means that c is
    not a collider.
    most: how many factors one experiment can manipulate. fixed: factors that cannot be
    manipulated. cost: function of a target set; default 1 for each experiment, and among plans
    with equally many experiments the one with the fewest manipulations.
    """
    p = len(G)
    free = [i for i in range(p) if i not in set(fixed)]
    top = min(most or len(free), len(free))
    need = demands(G, orient, pairs, total, direct)
    if not need:
        return Plan([], True, 0.0)
    sets = [c for s in range(1, top + 1) for c in itertools.combinations(free, s)]
    if len(sets) > 60_000:
        raise ValueError("too many target sets: limit `most`")
    A = np.array([[answers(t, d) for t in sets] for d in need], float)
    if not A.any(1).all():
        bad = need[int(np.argmin(A.any(1)))]
        raise ValueError(f"no allowed experiment answers the question {bad}")
    price = np.array([cost(t) if cost else 1 + len(t) / (10 * p * len(need)) for t in sets], float)
    r = milp(price, constraints=LinearConstraint(A, 1), integrality=np.ones(len(sets)),
             bounds=Bounds(0, 1), options={"time_limit": seconds})  # fmt: skip
    if r.x is None:
        raise RuntimeError("no plan found in the time allowed")
    chosen = [sets[i] for i in np.where(r.x > 0.5)[0]]
    return Plan(
        chosen, r.status == 0, float(len(chosen) if cost is None else price[r.x > 0.5].sum())
    )


def fewest(G) -> int:
    """Smallest number of experiments to orient all open edges if any set can be manipulated.

    ceil(log2 c) where c is the largest number of variables that are all joined by open edges
    (Hauser and Bühlmann 2014).
    """
    U = np.asarray(meek(G))
    U = U & U.T
    best = 1

    def grow(size, pool):
        nonlocal best
        best = max(best, size)
        for i, v in enumerate(pool):
            if size + len(pool) - i <= best:
                return
            grow(size + 1, [w for w in pool[i + 1 :] if U[v, w]])

    grow(0, list(range(len(U))))
    return ceil(log2(best)) if best > 1 else 0


def next_experiment(G, most=1, fixed=(), rule="entropy"):
    """The best next target set, given all results so far (one experiment at a time).

    Lists all graphs that agree with G and what each would show. entropy: expected remaining
    uncertainty, all graphs equally likely (He and Geng 2008); worst: largest remaining class.
    """
    D = members(G)
    free = [i for i in range(len(G)) if i not in set(fixed)]
    near = {i for e in undirected(meek(G)) for i in e}
    best = None
    for s in range(1, most + 1):
        for t in itertools.combinations([i for i in free if i in near], s):
            groups = {}
            for g in D:
                key = _cut(g, G, t).tobytes()
                groups[key] = groups.get(key, 0) + 1
            n = np.array(list(groups.values()), float)
            value = float(n @ np.log2(n) / len(D)) if rule == "entropy" else float(n.max())
            if best is None or value < best[0] - 1e-9:
                best = (value, t)
    if best is None:
        return None
    return best[1]


def _cut(D, G, target) -> np.ndarray:
    """The knowledge G after an experiment on the target if D is the true graph."""
    inside = np.zeros(len(D), bool)
    inside[list(target)] = True
    seen = D & (inside[:, None] != inside[None])
    return meek(G & ~seen.T)


def one_by_one(G, truth, most=1, fixed=(), rule="entropy") -> list[tuple[int, ...]]:
    """Run `next_experiment` against a known truth until all edges are oriented."""
    done = []
    while undirected(meek(G)):
        t = next_experiment(G, most, fixed, rule)
        H = None if t is None else _cut(truth, G, t)
        if H is None or np.array_equal(H, meek(G)):
            break  # the rest cannot be answered by the allowed experiments
        G = H
        done.append(t)
    return done


def guaranteed(G, targets) -> bool:
    """By brute force: do the targets orient every graph that agrees with G?"""
    return all(not undirected(_all(D, G, targets)) for D in members(G))


def _all(D, G, targets):
    for t in targets:
        G = _cut(D, G, t)
    return G


__all__ = [
    "Plan", "answers", "demands", "essential", "fewest", "guaranteed", "minimal_batch",
    "next_experiment", "one_by_one",
]  # fmt: skip
