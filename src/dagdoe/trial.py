"""From target sets to plots, and from data back to arrows."""

import itertools
from dataclasses import dataclass, field
from math import ceil, sqrt

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student

from .graph import _colliders, is_acyclic, meek, undirected


@dataclass
class System:
    """A linear system: each variable is a sum of its causes, own noise and hidden causes.

    B[a, b]: effect of a on b. hidden: {(a, b): strength} common causes that nobody measures.
    """

    B: np.ndarray
    sd: np.ndarray | float = 1.0
    hidden: dict[tuple[int, int], float] = field(default_factory=dict)

    @property
    def graph(self) -> np.ndarray:
        return self.B != 0

    def run(self, target, levels, rng) -> np.ndarray:
        """levels: (plots, factors in target), the settings that replace the natural causes."""
        n, p = len(levels), len(self.B)
        E = rng.normal(size=(n, p)) * self.sd
        for (a, b), h in self.hidden.items():
            u = rng.normal(size=n)
            E[:, a] += h * u
            E[:, b] += h * u
        B = self.B.copy()
        for j, a in enumerate(target):
            B[:, a] = 0
            E[:, a] = levels[:, j]
        return np.linalg.solve((np.eye(p) - B).T, E.T).T


def levels(size: int, plots: int, rng=None) -> np.ndarray:
    """Balanced settings -1/+1 for `size` factors, all pairs of factors independent.

    A full factorial if it fits, otherwise a regular fraction; plots must be a multiple of
    its number of runs. The order of the plots is random.
    """
    if size == 0:
        return np.zeros((plots, 0))
    fits = [m for m in range(1, size + 1) if 2**m > size and plots % 2**m == 0]
    if not fits:
        smallest = next(m for m in range(1, size + 1) if 2**m > size)
        raise ValueError(f"{size} factors need a multiple of {2**smallest} plots")
    m = max(fits)
    base = np.array(list(itertools.product((-1, 1), repeat=m)))
    words = sorted((w for r in range(1, m + 1) for w in itertools.combinations(range(m), r)),
                   key=lambda w: (len(w) != 1, -len(w)))  # fmt: skip
    X = np.stack([base[:, list(w)].prod(1) for w in words[:size]], 1)
    X = np.repeat(X, plots // len(X), 0)
    return X if rng is None else X[np.random.default_rng(rng).permutation(plots)]


def field_book(targets, plots: int, names, low_high=None, rng=None) -> list[dict]:
    """One row for each plot: the settings of the manipulated factors, "-" for the others."""
    rng, rows = np.random.default_rng(rng), []
    for e, t in enumerate(targets):
        for i, x in enumerate(levels(len(t), plots, rng)):
            row = dict(experiment=e + 1, plot=i + 1)
            for a, n in enumerate(names):
                lo, hi = (low_high or {}).get(n, ("low", "high"))
                row[n] = (hi if x[t.index(a)] > 0 else lo) if a in t else "-"
            rows.append(row)
    return rows


def _measured(X, target, y) -> np.ndarray:
    """The plots in which y was measured. The settings of the manipulated factors are known."""
    X = np.asarray(X, float)
    if not np.isfinite(X[:, list(target)]).all():
        raise ValueError("the settings of the manipulated factors must be complete")
    return X[np.isfinite(X[:, y])]


def effect(target, X, a: int, y: int) -> tuple[float, float, float]:
    """Effect of the manipulated factor a on y: estimate, standard error, p-value.

    A regression of y on all manipulated factors. Because they were set at random, hidden
    common causes do not bias it. Plots without a value of y (NaN) are left out.
    """
    X = _measured(X, target, y)
    Z = np.column_stack([np.ones(len(X)), X[:, list(target)]])
    df = len(X) - Z.shape[1]
    if df < 1 or np.linalg.matrix_rank(Z) < Z.shape[1]:
        raise ValueError(f"too few plots with a value of variable {y} for {len(target)} factors")
    G = np.linalg.inv(Z.T @ Z)
    b = G @ Z.T @ X[:, y]
    s2 = ((X[:, y] - Z @ b) ** 2).sum() / df
    j = 1 + list(target).index(a)
    se = sqrt(s2 * G[j, j])
    return float(b[j]), se, float(2 * student.sf(abs(b[j] / se), df))


def fit_linear(experiments, allowed=None) -> np.ndarray:
    """All direct effects B of a linear system from experiments [(target, X), ...].

    With the factors I set, the effect of a in I on y outside I is t(a, y) = B[a, y] plus the sum
    of t(a, u) B[u, y] over all u outside I. These equations are linear in B and hold with hidden
    common causes (Hyttinen, Eberhardt and Hoyer 2012). allowed: matrix of possible arrows.
    Missing measurements (NaN) are left out, variable by variable.
    """
    p = experiments[0][1].shape[1]
    ok = ~np.eye(p, dtype=bool) if allowed is None else np.asarray(allowed, bool)
    B = np.zeros((p, p))
    fits = []
    for t, X in experiments:
        t = list(t)
        free = [u for u in range(p) if u not in t]
        effects, n = np.zeros((len(t), p)), np.zeros(p)
        for u in free:
            Y = _measured(X, t, u)
            Z = np.column_stack([np.ones(len(Y)), Y[:, t]])
            if np.linalg.matrix_rank(Z) < Z.shape[1]:
                raise ValueError(f"too few plots with a value of variable {u}")
            effects[:, u], n[u] = np.linalg.lstsq(Z, Y[:, u], rcond=None)[0][1:], len(Y)
        fits.append((t, free, effects, n))
    for y in range(p):
        causes = np.where(ok[:, y])[0]
        rows, right = [], []
        for t, free, effects, n in fits:
            if y not in free:
                continue
            for i, a in enumerate(t):
                row = np.zeros(p)
                row[a] = 1.0
                for u in free:
                    if u != y:
                        row[u] += effects[i, u]
                rows.append(row * sqrt(n[y]))
                right.append(effects[i, y] * sqrt(n[y]))
        if not len(causes):
            continue
        A = np.array(rows)[:, causes] if rows else np.zeros((0, len(causes)))
        if np.linalg.matrix_rank(A) < len(causes):
            raise ValueError(f"the experiments do not determine all direct causes of variable {y}")
        B[causes, y] = np.linalg.lstsq(A, np.array(right), rcond=None)[0]
    return B


def orient(G, experiments, alpha: float = 0.05) -> np.ndarray:
    """Directions of the open edges from the data of all experiments [(target, X), ...].

    If a was manipulated and b was not, a -> b must show as an effect of a on b; no effect
    speaks for b -> a. The clearest edges are decided first, the rules of Meek add the rest,
    and a decision that would create a cycle or a new collider is not taken.
    """
    G = meek(G)
    votes = []
    for a, b in undirected(G):
        best = None
        for t, X in experiments:
            for x, y in ((a, b), (b, a)):
                if x in t and y not in t:
                    p = effect(t, X, x, y)[2]
                    way = (x, y) if p < alpha else (y, x)
                    # evidence: distance of the p-value from the limit, on the normal scale
                    sure = abs(norm.isf(max(p, 1e-300) / 2) - norm.isf(alpha / 2))
                    if best is None or sure > best[0]:
                        best = (sure, *way)
        if best:
            votes.append(best)
    for _, a, b in sorted(votes, reverse=True):
        if not (G[a, b] and G[b, a]):
            continue
        for x, y in ((a, b), (b, a)):
            H = G.copy()
            H[y, x] = False
            H = meek(H)
            if is_acyclic(H) and _colliders(H) <= _colliders(G):
                G = H
                break
    return G


def plots_needed(change: float, sd: float = 1.0, alpha=0.05, power=0.9, tests=1) -> int:
    """Plots of one experiment to notice that moving a from low to high changes b by `change`.

    sd: spread of b between plots with equal settings. tests: number of edges that must all
    be noticed at once (Bonferroni for the missed effects).
    """
    z = norm.isf(alpha / 2) + norm.isf((1 - power) / tests)
    return ceil((2 * z * sd / abs(change)) ** 2)
