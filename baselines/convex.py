"""Convex baseline: hierarchical SOCP of Pan et al., adapted to this problem.

The kinetic energy E(s) of each vehicle is the state and travel time enters through a
second-order cone. The first problem ignores the lateral conflicts and gives the crossing
order; the second one solves for the motion with that order fixed.

The time relaxation is usually not tight here, so the result is a relaxation benchmark. Its physical
precedence margins require a separate check (see the discussion in Section VI-D).
"""
import math
import time
import warnings

import cvxpy as cp
import numpy as np

from coordination.parameters import A_MAX, A_MIN, V_MAX

V_START = 0.05      # initial and minimum speed [m/s]
SPACING = 1.0       # largest grid step [m]


def solve(scenario, lam, solver="MOSEK"):
    """Returns T, E, the crossing order and the solution on the spatial grid.

    Use free-flow times if the first solve fails. A failed second solve raises cp.SolverError.
    """
    start = time.perf_counter()
    pairs = _conflict_pairs(scenario)
    grids = _grids(scenario, pairs)

    # Vehicles on the same path keep their order, also in the first problem.
    followers = {}
    for j, p in enumerate(scenario.path_ids):
        i = scenario.path_ids.index(p)
        if i != j:
            followers[i, j] = i
    try:
        first = _solve_socp(scenario, lam, grids, pairs, solver, leader=followers.get)
        upper_times, source = first["t"], "SOCP"
    except cp.SolverError:
        upper_times, source = [grid / V_MAX for grid in grids], "free_flow_fallback"
    order = _crossing_order(scenario, upper_times, grids, pairs)
    rank = {i: r for r, i in enumerate(order)}
    result = _solve_socp(scenario, lam, grids, pairs, solver,
                         leader=lambda ij: min(ij, key=rank.get))

    T = float(max(t[-1] for t in result["t"]))
    overlaps = physical_violations(grids, result["E"], scenario.masses, pairs, order)
    return {"order_source": source, "physical_overlaps": overlaps, "T": T, "E": _energy(scenario, grids, result["E"]), "order": order, "grids": grids,
            "t": result["t"], "kinetic_energy": result["E"], "runtime": time.perf_counter() - start}


def _key(s):
    return round(float(s), 10)


def _conflict_pairs(scenario):
    regions = {}
    for i, j, start, end, k in scenario.conflicts:
        start, end = np.clip([start, end], 0.0, scenario.lengths[i])
        regions.setdefault((min(i, j), max(i, j), k), {})[i] = (float(start), float(end))
    pairs = []
    for (i, j, k), region in sorted(regions.items()):
        if all(end - start > 1e-9 for start, end in region.values()):
            pairs.append((i, j, region[i], region[j]))
    return pairs


def _grids(scenario, pairs):
    """Conflict boundaries plus intermediate points, at most SPACING apart."""
    grids = []
    for v, length in enumerate(scenario.lengths):
        points = {0.0, _key(length)}
        for i, j, region_i, region_j in pairs:
            if v in (i, j):
                points |= {_key(s) for s in (region_i if v == i else region_j)}
        points = sorted(points)
        points[-1] = length
        fine = set()
        for lo, hi in zip(points[:-1], points[1:]):
            m = max(1, math.ceil((hi - lo) / SPACING)) if hi - lo > 1e-9 else 1
            fine |= {_key(lo + k * (hi - lo) / m) for k in range(m)}
        grid = sorted(fine | {_key(length)})
        grid[0], grid[-1] = 0.0, length
        grids.append(np.array(grid))
    return grids


def _index(grid, s):
    k = int(np.argmin(np.abs(grid - s)))
    if abs(grid[k] - s) > 1e-7:
        raise KeyError(s)
    return k


def _solve_socp(scenario, lam, grids, pairs, solver, leader):
    """leader((i, j)) returns the vehicle that crosses first, or None if this is left open."""
    n, masses, kappas = scenario.n, scenario.masses, scenario.kappas
    E, t, drive, brake, zeta, gain = [], [], [], [], [], []
    rho1, rho2 = [], []
    makespan = cp.Variable(nonneg=True)
    for grid in grids:
        K = len(grid)
        E.append(cp.Variable(K, nonneg=True))
        t.append(cp.Variable(K, nonneg=True))
        drive.append(cp.Variable(K - 1))
        brake.append(cp.Variable(K - 1, nonpos=True))
        zeta.append(cp.Variable(K, nonneg=True))        # bounds 1/v from above
        gain.append(cp.Variable(K - 1, nonneg=True))    # positive part of the energy change
        aux = [(cp.Variable(nonneg=True), cp.Variable(nonneg=True)) for _ in range(K)]
        rho1.append([a for a, _ in aux])
        rho2.append([b for _, b in aux])

    constraints = []
    for i, grid in enumerate(grids):
        m = float(masses[i])
        E_low, E_high = 0.5 * m * V_START ** 2, 0.5 * m * V_MAX ** 2

        def cone(k):
            # zeta >= 1/v  written as  rho1 rho2 >= sqrt(m/2), rho1^2 <= E, rho2 <= zeta
            a, b = rho1[i][k], rho2[i][k]
            lhs = cp.hstack([np.array([2 * (m / 2) ** 0.25]), cp.reshape(a - b, (1,), order="C")])
            return [cp.square(a) <= E[i][k], zeta[i][k] >= b, cp.norm(lhs, 2) <= a + b]

        constraints += [t[i][0] == 0, E[i][0] == E_low, E[i] >= E_low, E[i] <= E_high, makespan >= t[i][-1]]
        constraints += cone(0)
        for k, ds in enumerate(np.diff(grid)):
            ds = float(ds)
            constraints += [
                E[i][k + 1] == E[i][k] + ds * (drive[i][k] + brake[i][k]),
                t[i][k + 1] == t[i][k] + ds * zeta[i][k + 1],
                drive[i][k] <= m * A_MAX,
                drive[i][k] + brake[i][k] >= m * A_MIN]
            constraints += cone(k + 1)
            constraints += [gain[i][k] >= E[i][k + 1] - E[i][k]]

    for i, j, region_i, region_j in pairs:
        before = leader((i, j))
        if before == i:
            constraints.append(t[j][_index(grids[j], region_j[0])] >= t[i][_index(grids[i], region_i[1])])
        elif before == j:
            constraints.append(t[i][_index(grids[i], region_i[0])] >= t[j][_index(grids[j], region_j[1])])

    kinetic = cp.sum([cp.sum(g) for g in gain])
    drag = cp.sum([(2 * float(kappas[i]) / float(masses[i])) * float(ds) * E[i][k + 1]
                   for i, grid in enumerate(grids) for k, ds in enumerate(np.diff(grid))])
    # The small last term keeps vehicles other than the slowest one from waiting for nothing.
    objective = (lam * makespan / scenario.T0 + (1 - lam) * (kinetic + drag) / scenario.E0
                 + 1e-6 * cp.sum([t[i][-1] for i in range(n)]) / scenario.T0)

    problem = cp.Problem(cp.Minimize(objective), constraints)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem.solve(solver=solver)
    if problem.status != cp.OPTIMAL:
        raise cp.SolverError(f"SOCP: {problem.status}")
    return {"E": [x.value for x in E], "t": [x.value for x in t]}


def _crossing_order(scenario, t, grids, pairs):
    """Steps 1-5 of Pan et al.: sort by entry time, then swap neighbours that do not conflict
    and leave in the opposite order."""
    n = scenario.n
    entry, leave = np.full(n, np.inf), np.zeros(n)
    conflicting = set()
    for i, j, region_i, region_j in pairs:
        conflicting.add((i, j))
        for v, (start, end) in ((i, region_i), (j, region_j)):
            entry[v] = min(entry[v], t[v][_index(grids[v], start)])
            leave[v] = max(leave[v], t[v][_index(grids[v], end)])
    free = np.isinf(entry)
    entry[free] = 0.45 * np.array(scenario.lengths)[free] / V_MAX
    leave[free] = 0.55 * np.array(scenario.lengths)[free] / V_MAX

    order = sorted(range(n), key=lambda i: (entry[i], i))
    exit_rank = {v: r for r, v in enumerate(sorted(range(n), key=lambda i: (leave[i], i)))}
    swapped = True
    while swapped:
        swapped = False
        for k in range(n - 1):
            a, b = order[k], order[k + 1]
            if (min(a, b), max(a, b)) not in conflicting and exit_rank[b] < exit_rank[a]:
                order[k], order[k + 1] = b, a
                swapped = True
    return order


def _energy(scenario, grids, kinetic_energy):
    total = 0.0
    for grid, E, m, kappa in zip(grids, kinetic_energy, scenario.masses, scenario.kappas):
        E = np.maximum(E, 0.0)
        total += np.sum(np.maximum(np.diff(E, prepend=0.0), 0.0))
        total += np.sum(2 * kappa / m * 0.5 * (E[:-1] + E[1:]) * np.diff(grid))
    return float(total)

def physical_violations(grids, kinetic, masses, pairs, order):
    """Count precedence violations using motion reconstructed from energy on the spatial grid."""
    rank = {vehicle: k for k, vehicle in enumerate(order)}
    times = []
    for grid, energy, mass in zip(grids, kinetic, masses):
        if not np.all(np.isfinite(energy) & (energy > 0)):
            raise ValueError("Nonpositive or nonfinite SOCP kinetic energy")
        speed = np.sqrt(2 * energy / mass)
        times.append(np.r_[0., np.cumsum(2 * np.diff(grid) / (speed[:-1] + speed[1:]))])
    count = 0
    for i, j, ri, rj in pairs:
        ti = np.interp(ri, grids[i], times[i])
        tj = np.interp(rj, grids[j], times[j])
        margin = tj[0] - ti[1] if rank[i] < rank[j] else ti[0] - tj[1]
        count += int(margin < -1e-6)
    return count
