import itertools

import numpy as np
import pytest

import dagdoe as D


def random_dag(p, share, rng):
    order = rng.permutation(p)
    A = np.triu(rng.random((p, p)) < share, 1)
    G = np.zeros((p, p), bool)
    G[np.ix_(order, order)] = A
    return G


def all_dags(p):
    pairs = list(itertools.combinations(range(p), 2))
    for ways in itertools.product((0, 1, 2), repeat=len(pairs)):
        G = np.zeros((p, p), bool)
        for (a, b), w in zip(pairs, ways):
            if w:
                G[(a, b) if w == 1 else (b, a)] = True
        if D.is_acyclic(G):
            yield G


def kind(G):
    """Skeleton and colliders: graphs that agree in both cannot be told apart by observation."""
    S = G | G.T
    v = {
        (a, b, c)
        for c in range(len(G))
        for a, b in itertools.combinations(np.where(G[:, c])[0], 2)
        if not S[a, b]
    }
    return S.tobytes(), frozenset(v)


def test_number_of_graphs_with_four_variables():
    assert sum(1 for _ in all_dags(4)) == 543  # OEIS A003024


def test_essential_graph_is_the_union_of_its_class():
    """For all 543 graphs: an edge is open if and only if two members of the class disagree."""
    classes = {}
    for G in all_dags(4):
        classes.setdefault(kind(G), []).append(G)
    assert len(classes) == 185  # Gillispie and Perlman (2002)
    for group in classes.values():
        union = np.any(group, 0)
        E = D.essential(group[0])
        assert np.array_equal(E, union)
        assert {g.tobytes() for g in D.members(E)} == {g.tobytes() for g in group}


def test_interventions_split_the_class_as_defined():
    """With a target: two graphs agree if also the edges across its border agree."""
    rng = np.random.default_rng(0)
    for _ in range(40):
        G = random_dag(5, 0.7, rng)
        t = tuple(np.where(rng.random(5) < 0.5)[0])
        inside = np.isin(np.arange(5), t)
        cut = inside[:, None] != inside[None]
        same = [H for H in D.members(D.essential(G)) if np.array_equal(H & cut, G & cut)]
        assert np.array_equal(D.essential(G, [t]), np.any(same, 0))


def test_separating_every_open_edge_is_necessary_and_sufficient():
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(60):
        G = D.essential(random_dag(5, 0.6, rng))
        targets = [tuple(np.where(rng.random(5) < 0.4)[0]) for _ in range(rng.integers(1, 4))]
        apart = all(any((a in t) != (b in t) for t in targets) for a, b in D.undirected(G))
        assert D.guaranteed(G, targets) == apart
        seen.add(apart)
    assert seen == {True, False}


def test_minimal_batch_against_brute_force_and_the_formula():
    rng = np.random.default_rng(2)
    for _ in range(12):
        G = D.essential(random_dag(5, 0.8, rng))
        if not D.undirected(G):
            continue
        plan = D.minimal_batch(G)
        assert plan.optimal and D.guaranteed(G, plan.targets)
        assert len(plan.targets) == D.fewest(G)
        two = D.minimal_batch(G, most=2)
        sets = [c for s in (1, 2) for c in itertools.combinations(range(5), s)]
        for f in itertools.combinations(sets, len(two.targets) - 1):
            assert not D.guaranteed(G, f)


def test_known_sizes():
    # nothing known about p variables: ceil(log2 p) experiments
    for p, k in ((2, 1), (3, 2), (4, 2), (5, 3), (8, 3)):
        assert len(D.minimal_batch(D.with_order(p)).targets) == k == D.fewest(D.with_order(p))
    # one factor at a time: p - 1
    assert len(D.minimal_batch(D.with_order(6), most=1).targets) == 5
    # a chain has two colours
    chain = D.essential(D.dag("abcd", "a -> b -> c -> d"))
    assert len(D.undirected(chain)) == 3 and len(D.minimal_batch(chain).targets) == 1


def test_all_ordered_pairs_need_a_completely_separating_system():
    """Spencer (1970): the smallest k with C(k, k // 2) >= p."""
    from math import comb

    for p in (2, 3, 4, 6, 7):
        every = [(a, b) for a in range(p) for b in range(p) if a != b]
        k = next(k for k in range(1, 9) if comb(k, k // 2) >= p)
        plan = D.minimal_batch(D.with_order(p), orient=False, pairs=every)
        assert len(plan.targets) == k


def test_fixed_factors_and_other_questions():
    G = D.with_order(4, last=[3])
    plan = D.minimal_batch(G, fixed=[3], pairs=[(0, 3), (1, 3)], direct=[(0, (1, 2), 3)])
    assert any({0, 1, 2} <= set(t) for t in plan.targets)
    assert all(3 not in t for t in plan.targets)
    with pytest.raises(ValueError, match="no allowed experiment"):
        D.minimal_batch(G, fixed=[0, 1])
    with pytest.raises(ValueError, match="no allowed experiment"):
        D.minimal_batch(G, most=2, direct=[(0, (1, 2), 3)])
    dear = D.minimal_batch(D.with_order(3), cost=lambda t: 1 + 10 * (0 in t))
    assert all(0 not in t for t in dear.targets) and dear.cost == 2


def test_one_by_one_ends_with_the_truth_and_needs_no_more_on_average():
    rng = np.random.default_rng(3)
    steps, batch = [], []
    for _ in range(25):
        T = random_dag(6, 0.7, rng)
        G = D.essential(T)
        if not D.undirected(G):
            continue
        path = D.one_by_one(G, T, most=1)
        assert np.array_equal(D.essential(T, path), T)
        steps.append(len(path))
        batch.append(len(D.minimal_batch(G, most=1).targets))
    assert np.mean(steps) <= np.mean(batch)


def test_pc_returns_the_essential_graph_for_exact_correlations():
    rng = np.random.default_rng(4)
    for _ in range(20):
        T = random_dag(6, 0.4, rng)
        B = T * rng.uniform(0.5, 1.2, T.shape) * rng.choice([-1, 1], T.shape)
        M = np.linalg.inv(np.eye(6) - B)
        S = M.T @ M
        C = S / np.sqrt(np.outer(np.diag(S), np.diag(S)))
        assert np.array_equal(D.pc(C, 10**7, 0.0001), D.essential(T))


@pytest.mark.parametrize("size,plots", [(1, 8), (2, 8), (3, 8), (4, 8), (4, 16), (7, 8), (5, 24)])
def test_levels_are_balanced_and_independent(size, plots):
    X = D.levels(size, plots, 0)
    assert X.shape == (plots, size)
    assert np.allclose(X.sum(0), 0) and np.allclose(X.T @ X, plots * np.eye(size))


def test_effects_of_a_simulated_system():
    names = ["n", "m", "y"]
    G = D.dag(names, "n -> m -> y", "n -> y")
    B = np.zeros((3, 3))
    B[0, 1], B[1, 2], B[0, 2] = 0.8, 0.7, 0.5
    s = D.System(B, 1.0, {(1, 2): 1.0})
    rng = np.random.default_rng(5)
    X = s.run((0,), D.levels(1, 40000, rng), rng)
    assert D.effect((0,), X, 0, 2)[0] == pytest.approx(0.5 + 0.8 * 0.7, abs=0.03)
    # adjusting for the mediator is biased by the hidden cause, manipulating it is not
    A = np.column_stack([np.ones(len(X)), X[:, :2]])
    assert np.linalg.lstsq(A, X[:, 2], rcond=None)[0][1] < 0.3
    X = s.run((0, 1), D.levels(2, 40000, rng), rng)
    assert D.effect((0, 1), X, 0, 2)[0] == pytest.approx(0.5, abs=0.03)
    assert np.array_equal(s.graph, G)


def test_total_effects_forbid_setting_what_may_lie_between():
    chain = D.dag("abcd", "a -> b -> c", "d -> c")
    plan = D.minimal_batch(chain, total=[(0, 2), (3, 2)], orient=False)
    assert plan.targets == [(0, 3)]  # d is not between a and c
    plan = D.minimal_batch(chain, total=[(0, 2), (1, 2)], orient=False)
    assert plan.targets == [(0,), (1,)]
    assert (
        len(D.minimal_batch(D.with_order(5, last=[4]), total=[(a, 4) for a in range(4)]).targets)
        == 4
    )


def test_all_direct_effects_of_a_linear_system_with_hidden_causes():
    rng = np.random.default_rng(8)
    for _ in range(5):
        T = random_dag(5, 0.7, rng)
        B = T * rng.uniform(0.4, 1.0, T.shape) * rng.choice([-1, 1], T.shape)
        s = D.System(B, 1.0, {(0, 1): 1.0, (2, 4): -0.8, (1, 3): 0.7})
        every = [(a, b) for a in range(5) for b in range(5) if a != b]
        targets = D.minimal_batch(D.with_order(5), orient=False, pairs=every).targets
        assert len(targets) == 4
        data = [(t, s.run(t, D.levels(len(t), 80000, rng), rng)) for t in targets]
        assert np.allclose(D.fit_linear(data), B, atol=0.05)
        with pytest.raises(ValueError, match="do not determine"):
            D.fit_linear(data[:1])


def test_orientation_from_data():
    rng = np.random.default_rng(6)
    right = 0
    for _ in range(20):
        T = random_dag(6, 0.6, rng)
        s = D.System(T * rng.uniform(0.7, 1.2, T.shape))
        G = D.essential(T)
        plan = D.minimal_batch(G)
        E = [(t, s.run(t, D.levels(len(t), 128, rng), rng)) for t in plan.targets]
        right += np.array_equal(D.orient(G, E, 0.01), T)
    assert right >= 17


def test_number_of_plots():
    n = D.plots_needed(1.0, 1.0, 0.05, 0.9)
    assert n == 43
    rng = np.random.default_rng(7)
    s = D.System(np.array([[0, 0.5], [0, 0]]))
    hits = [
        D.effect((0,), s.run((0,), D.levels(1, n + 1, rng), rng), 0, 1)[2] < 0.05
        for _ in range(2000)
    ]
    assert np.mean(hits) == pytest.approx(0.9, abs=0.025)


def test_field_book():
    rows = D.field_book([(0, 2)], 8, ["n", "m", "w"], {"n": (0, 120)}, 0)
    assert len(rows) == 8 and {r["n"] for r in rows} == {0, 120} and {r["m"] for r in rows} == {"-"}


def test_missing_measurements_do_not_turn_arrows_around():
    """One NaN gave p = NaN, which counted as "no effect": all arrows were reversed."""
    B = np.zeros((3, 3))
    B[0, 1], B[1, 2] = 1.5, 1.2
    rng = np.random.default_rng(0)
    system, G = D.System(B), D.essential(B != 0)
    tests = [((k,), system.run((k,), D.levels(1, 40, rng), rng)) for k in (0, 1)]
    assert np.array_equal(D.orient(G, tests), B != 0)
    tests[0][1][3, 1] = tests[1][1][5, 2] = np.nan
    assert np.array_equal(D.orient(G, tests), B != 0)


def test_leaving_out_a_value_equals_deleting_the_plot():
    rng = np.random.default_rng(1)
    X = D.System(np.triu(rng.normal(size=(4, 4)), 1)).run((0, 1), D.levels(2, 24, rng), rng)
    gap = X.copy()
    gap[7, 3] = np.nan
    keep = np.arange(24) != 7
    assert D.effect((0, 1), gap, 0, 3) == pytest.approx(D.effect((0, 1), X[keep], 0, 3))
    assert D.effect((0, 1), gap, 0, 2) == pytest.approx(D.effect((0, 1), X, 0, 2))
    gap[3:, 3] = np.nan
    with pytest.raises(ValueError, match="too few plots"):
        D.effect((0, 1), gap, 0, 3)
    gap[0, 0] = np.nan
    with pytest.raises(ValueError, match="settings"):
        D.effect((0, 1), gap, 0, 2)


def test_linear_system_with_gaps():
    rng = np.random.default_rng(2)
    B = np.zeros((3, 3))
    B[0, 1], B[1, 2], B[0, 2] = 1.0, -0.8, 0.5
    system = D.System(B, hidden={(1, 2): 1.0})
    tests = []
    for t in ((0,), (1,), (2,), (0, 1)):
        X = system.run(t, D.levels(len(t), 8000, rng), rng)
        free = [u for u in range(3) if u not in t]
        X[np.ix_(rng.choice(8000, 1500, replace=False), free[:1])] = np.nan
        tests.append((t, X))
    assert np.allclose(D.fit_linear(tests, np.triu(np.ones((3, 3), bool), 1)), B, atol=0.1)
