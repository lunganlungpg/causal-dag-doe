"""Causal graphs as boolean matrices: G[a, b] is an arrow a -> b; both directions: undirected.

Undirected edges are those whose direction the available knowledge leaves open.
"""

import itertools
from math import erf, log, sqrt

import numpy as np


def dag(names, *arrows: str) -> np.ndarray:
    """dag(["a", "b", "c"], "a -> b", "b -> c")"""
    at = {n: i for i, n in enumerate(names)}
    G = np.zeros((len(names),) * 2, bool)
    for arrow in arrows:
        chain = [at[x.strip()] for x in arrow.split("->")]
        for a, b in itertools.pairwise(chain):
            G[a, b] = True
    if not is_acyclic(G):
        raise ValueError("the arrows form a cycle")
    return G


def is_acyclic(G) -> bool:
    """Of the directed part; undirected edges are ignored."""
    D = (G & ~G.T).astype(int)
    left = np.ones(len(D), bool)
    while left.any():
        free = left & (D[left].sum(0) == 0)
        if not free.any():
            return False
        left &= ~free
    return True


def undirected(G) -> list[tuple[int, int]]:
    return [(int(a), int(b)) for a, b in zip(*np.where(np.triu(G & G.T)))]


def meek(G) -> np.ndarray:
    """Orient all edges that follow from the others (the four rules of Meek 1995)."""
    G = np.asarray(G, bool).copy()
    while True:
        D, U, S = G & ~G.T, G & G.T, G | G.T
        d, far = D.astype(int), (~S).astype(int)
        np.fill_diagonal(far, 0)
        rule = (d.T @ far).astype(bool)  # a <- c, c not adjacent to b
        rule |= (d @ d).astype(bool)  # a -> c -> b
        p = len(G)
        for a, b in zip(*np.where(U & ~rule)):
            both = np.where(U[a] & D[:, b])[0]  # a - c -> b
            if any(not S[c, e] for c, e in itertools.combinations(both, 2)):
                rule[a, b] = True
            for c in range(p):  # a - c -> e -> b, c not adjacent to b, a adjacent to e
                if U[a, c] and not S[c, b] and (D[c] & D[:, b] & S[a]).any():
                    rule[a, b] = True
        new = U & rule
        new &= ~new.T  # contradictions can only come from impossible input
        if not new.any():
            return G
        a, b = np.argwhere(new)[0]
        G[b, a] = False


def essential(D, targets=()) -> np.ndarray:
    """What observational data and interventions on the targets reveal about the graph D.

    Known: the skeleton, the colliders a -> c <- b without an edge a - b, the direction of
    every edge that enters a target set from outside or leaves it, and what follows.
    """
    D = np.asarray(D, bool)
    S = D | D.T
    known = np.zeros_like(D)
    for c in range(len(D)):
        for a, b in itertools.combinations(np.where(D[:, c])[0], 2):
            if not S[a, b]:
                known[a, c] = known[b, c] = True
    for t in targets:
        inside = np.zeros(len(D), bool)
        inside[list(t)] = True
        known |= D & (inside[:, None] != inside[None])
    return meek(S & ~known.T)


def members(G, limit: int = 100_000) -> list[np.ndarray]:
    """All directed acyclic graphs that agree with G."""
    G = meek(G)
    open_edges = undirected(G)
    if not open_edges:
        return [G]
    out = []
    a, b = open_edges[0]
    for x, y in ((a, b), (b, a)):
        H = G.copy()
        H[y, x] = False
        H = meek(H)
        if is_acyclic(H) and _colliders(H) <= _colliders(G):
            out += members(H, limit)
        if len(out) > limit:
            raise ValueError(f"more than {limit} graphs")
    return out


def _colliders(G) -> set[tuple[int, int, int]]:
    D, S = G & ~G.T, G | G.T
    return {
        (int(a), int(b), c)
        for c in range(len(G))
        for a, b in itertools.combinations(np.where(D[:, c])[0], 2)
        if not S[a, b]
    }


def ancestors(D) -> np.ndarray:
    """R[a, b]: a directed path leads from a to b."""
    R = np.asarray(D, bool).copy()
    for c in range(len(R)):
        R |= R[:, [c]] & R[[c]]
    return R


def with_order(p: int, first=(), last=()) -> np.ndarray:
    """Nothing known about the edges: all possible, except into `first` and out of `last`."""
    G = ~np.eye(p, dtype=bool)
    for a in first:
        G[:, a] = False
    for b in last:
        G[b, :] = False
    return G


def pc(C, n: int, alpha: float = 0.01, most: int | None = None) -> np.ndarray:
    """The PC algorithm for normal data: from a correlation matrix to the open graph.

    An edge is dropped if some set of neighbours makes the partial correlation vanish.
    Assumes no hidden common causes. n: number of observations.
    """
    p = len(C)
    S = ~np.eye(p, dtype=bool)
    apart = {}
    limit = _normal_quantile(1 - alpha / 2)
    for size in range((most if most is not None else p - 2) + 1):
        near = [np.where(S[a])[0] for a in range(p)]  # fixed during one round: order-free
        for a, b in itertools.combinations(range(p), 2):
            if not S[a, b]:
                continue
            for x, y in ((a, b), (b, a)):
                others = [int(c) for c in near[x] if c != y]
                for given in itertools.combinations(others, size):
                    if n - size - 3 <= 0:
                        continue
                    P = np.linalg.inv(C[np.ix_([a, b, *given], [a, b, *given])])
                    r = np.clip(-P[0, 1] / sqrt(P[0, 0] * P[1, 1]), -0.999999, 0.999999)
                    if abs(0.5 * log((1 + r) / (1 - r))) * sqrt(n - size - 3) < limit:
                        S[a, b] = S[b, a] = False
                        apart[a, b] = set(given)
                        break
                if not S[a, b]:
                    break
    G = S.copy()
    for c in range(p):
        for a, b in itertools.combinations(np.where(S[c])[0], 2):
            if not S[a, b] and c not in apart[int(a), int(b)] and G[a, c] and G[b, c]:
                G[c, a] = G[c, b] = False
    return meek(G)


def _normal_quantile(q: float) -> float:
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 + erf(mid / sqrt(2))) / 2 < q else (lo, mid)
    return (lo + hi) / 2
