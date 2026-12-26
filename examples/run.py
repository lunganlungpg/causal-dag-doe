"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import sys

import figstyle as fs
import numpy as np

import dagdoe as D

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])

# An invented field system. The arrows are plausible, not established facts.
NAMES = ["genotype", "nitrogen", "moisture", "soil pH", "microbiome", "leaf N", "disease", "yield"]
FARM = D.dag(
    NAMES, "nitrogen -> soil pH -> microbiome", "moisture -> microbiome", "genotype -> microbiome",
    "microbiome -> disease", "genotype -> disease", "moisture -> disease", "nitrogen -> leaf N",
    "moisture -> leaf N", "microbiome -> leaf N", "leaf N -> yield", "disease -> yield", "moisture -> yield",
)  # fmt: skip


def random_dag(p, share, rng):
    order = rng.permutation(p)
    G = np.zeros((p, p), bool)
    G[np.ix_(order, order)] = np.triu(rng.random((p, p)) < share, 1)
    return G


TIERS = D.with_order(8, first=[0], last=[7])  # nothing causes the genotype, yield causes nothing
SET = list(range(7))  # variety, fertiliser, irrigation, lime, inoculum, leaf spray, fungicide
EVERY = [(a, y) for a in SET for y in range(1, 8) if a != y]


def open_dag(p, rng):
    """A random graph without colliders: observation reveals no direction at all."""
    G = np.zeros((p, p), bool)
    for i in range(1, p):
        j = rng.integers(i)
        G[j, i] = True
        G[:, i] |= G[:, j] & (rng.random(p) < 0.6)
    q = rng.permutation(p)
    return G[np.ix_(q, q)]


def farm():
    """How many experiments answer which questions about the farm system."""
    asks = {
        "direction of all arrows": {},
        "all direct effects, linear, hidden causes allowed": dict(orient=False, pairs=EVERY),
        "total effect of each on yield": dict(orient=False, total=[(a, 7) for a in SET]),
        "direct effect of nitrogen on yield": dict(orient=False, direct=[(1, (3, 4, 5, 6), 7)]),
    }
    rows, plans = [], {}
    for name, ask in asks.items():
        row = dict(question=name)
        for most in (1, 2, 3, 7):
            try:
                plans[name] = D.minimal_batch(TIERS, most=most, fixed=[7], **ask)
                row[f"most_{most}"] = len(plans[name].targets)
            except ValueError:
                row[f"most_{most}"] = "–"
        rows.append(row)
        print(name, plans[name].table(NAMES), sep="\n")
    fs.table("farm", rows)
    return plans["direction of all arrows"].targets


def counts():
    """Number of experiments on random dense graphs with six variables."""
    rng = np.random.default_rng(0)
    rows = {}
    for _ in range(5 if QUICK else 150):
        T = random_dag(6, 0.75, rng)
        G = D.essential(T)
        if not D.undirected(G):
            continue
        k = rng.permutation([i for i in range(6) if any(i in e for e in D.undirected(G))])
        H, n = G, 0
        for _ in k:  # one factor after the other in random order, stop when all is known
            if not D.undirected(H):
                break
            n, H = n + 1, D.essential(T, [(int(b),) for b in k[: n + 1]])
        got = {
            "one factor each, random order": (1, n),
            "one factor each, batch": (1, len(D.minimal_batch(G, most=1).targets)),
            "one factor each, one by one": (1, len(D.one_by_one(G, T, most=1))),
            "two factors each, batch": (2, len(D.minimal_batch(G, most=2).targets)),
            "two factors each, one by one": (2, len(D.one_by_one(G, T, most=2))),
            "any number, batch": (6, len(D.minimal_batch(G).targets)),
            "any number, one by one": (6, len(D.one_by_one(G, T, most=6))),
        }
        for name, (m, v) in got.items():
            rows.setdefault((name, m), []).append(v)
    out = [
        dict(strategy=n, most=m, mean=float(np.mean(v)), worst=int(max(v)), graphs=len(v))
        for (n, m), v in rows.items()
    ]
    fs.table("counts", out, 3)
    return out


def plots():
    """The same number of plots in few multi-factor or in many single-factor experiments."""
    rows = []
    for total in (96, 240) if QUICK else (48, 96, 144, 192, 288, 384, 576):
        rng = np.random.default_rng(1)
        got = {"multi": [], "single": []}
        number = {"multi": [], "single": []}
        for _ in range(8 if QUICK else 400):
            T = open_dag(8, rng)
            G, open_edges = D.essential(T), D.undirected(T | T.T)
            B = T * rng.uniform(0.4, 0.9, T.shape) * rng.choice([-1, 1], T.shape)
            for name, most in (("multi", None), ("single", 1)):
                targets = D.minimal_batch(G, most=most).targets
                n = max(8, total // len(targets) // 8 * 8)
                data = [(t, D.System(B).run(t, D.levels(len(t), n, rng), rng)) for t in targets]
                H = D.orient(G, data)
                got[name].append(
                    np.mean([H[a, b] == T[a, b] and H[b, a] == T[b, a] for a, b in open_edges])
                )
                number[name].append(len(targets))
        row = dict(plots=total)
        for name in got:
            row |= {f"{name}_experiments": float(np.mean(number[name])), f"{name}_arrows_right": 100 * float(np.mean(got[name])),
                    f"{name}_all_right": 100 * float(np.mean(np.array(got[name]) == 1))}  # fmt: skip
        rows.append(row)
    fs.table("plots", rows, 3)
    return rows


def linear():
    """All direct effects of the farm system from the same number of plots, with hidden causes."""
    multi = D.minimal_batch(TIERS, fixed=[7], orient=False, pairs=EVERY).targets
    single = [(a,) for a in SET]
    rows = []
    for total in (560,) if QUICK else (280, 560, 1120, 2240):
        rng = np.random.default_rng(4)
        err = {"multi": [], "single": []}
        for _ in range(5 if QUICK else 300):
            B = FARM * rng.uniform(0.4, 0.9, FARM.shape) * rng.choice([-1, 1], FARM.shape)
            s = D.System(B, 1.0, {(4, 7): 0.7, (3, 5): 0.7})
            for name, targets in (("multi", multi), ("single", single)):
                data = [
                    (t, s.run(t, D.levels(len(t), total // len(targets) // 8 * 8, rng), rng))
                    for t in targets
                ]
                E = D.fit_linear(data, TIERS) - B
                err[name].append(np.sqrt(np.mean(E[TIERS] ** 2)))
        rows.append(dict(plots=total, multi_experiments=len(multi), single_experiments=len(single))
                    | {f"{k}_error": float(np.median(v)) for k, v in err.items()})  # fmt: skip
    fs.table("linear", rows, 3)


def mediation():
    """Direct effect of nitrogen on yield, 0.3; the rest goes through the microbiome."""
    rng = np.random.default_rng(2)
    B = np.zeros((3, 3))
    B[0, 1], B[1, 2], B[0, 2] = 0.8, 0.6, 0.3
    rows = []
    for hidden in (0.0, 0.5, 1.0):
        s = D.System(B, 1.0, {(1, 2): hidden})
        est = {"adjusted": [], "factorial": []}
        for _ in range(50 if QUICK else 4000):
            X = s.run((0,), D.levels(1, 64, rng), rng)
            A = np.column_stack([np.ones(64), X[:, :2]])
            est["adjusted"].append(np.linalg.lstsq(A, X[:, 2], rcond=None)[0][1])
            X = s.run((0, 1), D.levels(2, 64, rng), rng)
            est["factorial"].append(D.effect((0, 1), X, 0, 2)[0])
        rows.append(
            dict(hidden_cause=hidden, truth=0.3)
            | {
                f"{k}_{f}": float(g(v))
                for k, v in est.items()
                for f, g in (("mean", np.mean), ("sd", np.std))
            }
        )
    fs.table("mediation", rows, 3)
    return rows


def observed():
    """Before the experiments: how well does the PC algorithm find the open graph?"""
    rng = np.random.default_rng(3)
    rows = []
    for n in (100,) if QUICK else (50, 100, 200, 500, 2000):
        miss, extra, same = [], [], []
        for _ in range(5 if QUICK else 200):
            B = FARM * rng.uniform(0.4, 0.9, FARM.shape) * rng.choice([-1, 1], FARM.shape)
            X = D.System(B).run((), np.zeros((n, 0)), rng)
            G = D.pc(np.corrcoef(X.T), n)
            S, T = G | G.T, FARM | FARM.T
            miss.append((T & ~S).sum() / T.sum())
            extra.append((S & ~T).sum() / 2)
            same.append(np.array_equal(G, D.essential(FARM)))
        rows.append(
            dict(
                plots=n,
                edges_missed=100 * float(np.mean(miss)),
                false_edges=float(np.mean(extra)),
                graph_right=100 * float(np.mean(same)),
            )
        )
    fs.table("observed", rows, 3)


def draw(ax, G, target, title):
    at = {
        0: (0, 2),
        1: (0, 0),
        2: (0, 1),
        3: (1.15, 0.25),
        4: (1.15, 1.55),
        5: (2.3, 0.75),
        6: (2.3, 2.1),
        7: (3.4, 1.3),
    }
    for a in range(8):
        for b in range(8):
            if not G[a, b] or (G[b, a] and not FARM[a, b]):
                continue
            seen = (a in target) != (b in target)
            both = G[b, a]
            ax.annotate("", at[b], at[a], arrowprops=dict(arrowstyle="-|>" if seen or not both else "-", color=fs.BLUE if seen else "#c9c7c0",
                        lw=2 if seen else 1.2, shrinkA=17, shrinkB=17, mutation_scale=13))  # fmt: skip
    for i, (x, y) in at.items():
        on = i in target
        ax.text(x, y, NAMES[i], ha="center", va="center", fontsize=8.5, color="white" if on else "#191919",
                bbox=dict(boxstyle="round,pad=.35", fc=fs.ORANGE if on else "white", ec=fs.ORANGE if on else "#8b8a85"))  # fmt: skip
    ax.set(xlim=(-0.6, 4.0), ylim=(-0.5, 2.6), title=title)
    ax.title.set_fontsize(10)
    ax.axis("off")


def main():
    targets = farm()
    counts()
    rows = plots()
    linear()
    mediation()
    observed()
    fig, ax = fs.plt.subplots(1, len(targets) + 1, figsize=(3.7 * (len(targets) + 1), 3.3))
    for i, t in enumerate(targets):
        draw(ax[i], TIERS & (FARM | FARM.T), t, f"Experiment {i + 1} settles the blue arrows")
    n = [r["plots"] for r in rows]
    for key, color, mark, label in (
        ("multi", fs.BLUE, "o", "multi-factor"),
        ("single", fs.GREY, "s", "single-factor"),
    ):
        m = np.mean([r[f"{key}_experiments"] for r in rows])
        ax[-1].plot(
            n,
            [r[f"{key}_arrows_right"] for r in rows],
            mark + "-",
            color=color,
            label=f"{label}, {m:.1f} experiments",
        )
    ax[-1].set(
        xlabel="plots in total",
        ylabel="% of open arrows right",
        title="Same number of plots, 400 random graphs",
    )
    ax[-1].title.set_fontsize(10)
    ax[-1].legend(fontsize=8, loc="lower right")
    fs.save(fig, "plan")


if __name__ == "__main__":
    main()
