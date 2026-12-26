"""Insertion orders: PGGO (Section IV) and the conflict-graph baseline."""
import numpy as np

from .graph_search import PlanningError
from .parameters import PGGO_WEIGHTS
from .planner import Plan, first_pair


def _pairs(scenario):
    """Group conflict intervals by vehicle pair: {(i, j): [(interval_i, interval_j), ...]}, i < j."""
    regions = {}
    for i, _, start, end, k in scenario.conflicts:
        regions.setdefault(k, {})[i] = np.array([start, end]) / scenario.lengths[i]
    pairs = {}
    for region in regions.values():
        i, j = sorted(region)
        pairs.setdefault((i, j), []).append((region[i], region[j]))
    return pairs


def _pair_metrics(scenario, pairs):
    """Averages d, g, h, xi of (20) for every ordered pair (candidate, other)."""
    n = scenario.n
    mean_mass = scenario.masses.mean()
    d = np.zeros((n, n))
    g, h, xi = np.ones((n, n)), np.ones((n, n)), np.ones((n, n))    # values without a conflict
    for (i, j), regions in pairs.items():
        q = np.clip(np.array(regions), 0.0, 1.0)                    # region, vehicle, start/end
        a = 1 + 0.5 * (q[:, 0, 1] - q[:, 0, 0] + q[:, 1, 1] - q[:, 1, 0]) \
            + (scenario.masses[i] + scenario.masses[j]) / (8 * mean_mass)
        a = a / a.sum()
        for u, v, (qu, qv) in ((i, j, (q[:, 0], q[:, 1])), (j, i, (q[:, 1], q[:, 0]))):
            overlap = np.minimum(qu[:, 1], qv[:, 1]) - np.maximum(qu[:, 0], qv[:, 0])
            d[u, v] = a @ np.maximum(overlap, 0)
            g[u, v] = a @ np.maximum(qu[:, 0] - qv[:, 1], 0)
            h[u, v] = a @ np.maximum(qv[:, 0] - qu[:, 1], 0)
            xi[u, v] = a @ qu[:, 0]
    return d, g, h, xi


def pggo(scenario, lam, weights=None):
    """Planner-guided greedy ordering. Returns the insertion order and the resulting plan."""
    w = {**PGGO_WEIGHTS, **(weights or {})}
    n = scenario.n
    pairs = _pairs(scenario)

    # weighted conflict graph (19)
    W = np.zeros((n, n))
    for (i, j), regions in pairs.items():
        W[i, j] = W[j, i] = sum(1 + 0.5 * ((qi[1] - qi[0]) + (qj[1] - qj[0])) for qi, qj in regions)
    degree = W.sum(axis=1)
    scale = degree.max() if degree.max() > 0 else 1.0
    c = degree / scale
    leaf = np.divide(W.max(axis=1), degree, out=np.ones(n), where=degree > 0)
    mass = scenario.masses / scenario.masses.mean()
    d, g, h, xi = _pair_metrics(scenario, pairs)

    # seed pair (24); the last term only makes ties deterministic
    a, b = np.arange(n)[:, None], np.arange(n)[None, :]
    seed = (w["d"] * d - w["g"] * g - w["s"] * (c[a] + c[b])
            + 0.25 * w["l"] * (leaf[a] + leaf[b]) / 2 - w["m"] * (mass[a] + mass[b])
            + 1e-12 * (10000 * a + b))
    np.fill_diagonal(seed, np.inf)
    group = None
    for k in np.argsort(seed, axis=None)[:n * (n - 1)]:
        order = [int(k) // n, int(k) % n]
        try:
            group = first_pair(scenario, *order, lam)
            break
        except PlanningError:
            continue
    if group is None:
        raise PlanningError("no feasible first pair")

    pair_weight = np.where(W > 0, W, 0.25)
    while len(order) < n:
        rest = [i for i in range(n) if i not in order]
        r = (len(order) - 2) / (n - 2)
        pw = pair_weight[np.ix_(rest, order)]
        D, G, V, Xi = ((pw * m[np.ix_(rest, order)]).sum(axis=1) / pw.sum(axis=1) for m in (d, g, h, xi))
        F = W[np.ix_(rest, rest)].sum(axis=1) / scale
        C = W[np.ix_(rest, order)].sum(axis=1) / scale
        score = (w["d"] * D - w["g"] * G - w["v"] * V - w["xi"] * Xi
                 + (1 - r) * (w["l"] * leaf[rest] - w["f"] * (w["theta"] * F + (1 - w["theta"]) * c[rest]))
                 - w["c"] * r * C - w["m"] * mass[rest] + 1e-12 * np.array(rest))
        for k in np.argsort(score):
            try:
                group = group.insert(rest[k], lam)
            except PlanningError:
                continue
            order.append(rest[k])
            break
        else:
            raise PlanningError("no remaining vehicle can be inserted")
    return order, Plan(group)


def conflict_graph_order(scenario, span_weight=2.0, mass_weight=0.1):
    """Static WCG baseline: strongest edge first, then the vehicle most connected to the group."""
    n = scenario.n
    masses = scenario.masses
    W = np.zeros((n, n))
    for (i, j), regions in _pairs(scenario).items():
        for qi, qj in regions:
            W[i, j] += (1 + span_weight * ((qi[1] - qi[0]) + (qj[1] - qj[0])) / 2
                        + mass_weight * (masses[i] + masses[j]) / (2 * masses.mean()))
    W += W.T
    degree = W.sum(axis=1)
    if not W.any():
        return sorted(range(n), key=lambda i: (-masses[i], i))
    a, b = np.unravel_index(int(np.argmax(np.triu(W))), W.shape)
    order = sorted((int(a), int(b)), key=lambda i: (degree[i], masses[i], -i), reverse=True)
    while len(order) < n:
        rest = [i for i in range(n) if i not in order]
        order.append(max(rest, key=lambda i: (W[i, order].sum(), degree[i], masses[i], -i)))
    return order
