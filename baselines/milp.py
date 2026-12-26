"""MILP baseline: hierarchical coordination of Chalaki and Malikopoulos, adapted to this problem.

Upper level: arrival times at the conflict boundaries that minimise the makespan (HiGHS).
Lower level: minimum-effort speed profile between consecutive boundaries.
"""
import time

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, diags, lil_matrix, vstack

from coordination.parameters import A_MAX, A_MIN, V_MAX

BRAKE = -A_MIN


def solve(scenario, headway=0.0, time_limit=600.0, dt=0.05):
    """Schedule all vehicles and reconstruct their speed profiles.

    Returns a dict with T, E, the solver status and the profiles. T and E are None if no
    schedule was found within the time limit.
    """
    n, lengths = scenario.n, scenario.lengths

    points = [{0.0, L} for L in lengths]
    region = {}
    for i, _, start, end, k in scenario.conflicts:
        start, end = (float(np.clip(q, 0.0, lengths[i])) for q in (start, end))
        points[i] |= {start, end}
        region.setdefault(k, []).append((i, start, end))
    points = [sorted(p) for p in points]
    speeds = [_boundary_speeds(np.array(p), L) for p, L in zip(points, lengths)]
    pairs = [(i, j, points[i].index(ai), points[i].index(bi), points[j].index(aj), points[j].index(bj))
             for (i, ai, bi), (j, aj, bj) in region.values()]

    # Variables: arrival time at every point, one binary per conflict, makespan.
    offset = np.cumsum([0] + [len(p) for p in points])
    n_t, n_b = int(offset[-1]), len(pairs)
    makespan = n_t + n_b
    big_m = 2 * ((n + 2) * max(lengths) / V_MAX + (n + 2) * headway + 10)

    rows, low, high = [], [], []

    def add(coefficients, lb, ub):
        rows.append(coefficients)
        low.append(lb)
        high.append(ub)

    for i in range(n):
        add({offset[i]: 1}, 0, 0)
    for i in range(n):
        for k in range(len(points[i]) - 1):
            shortest, longest = _travel_time_bounds(points[i][k + 1] - points[i][k], speeds[i][k], speeds[i][k + 1])
            add({offset[i] + k + 1: 1, offset[i] + k: -1}, shortest, longest)
    for p, (i, j, i_in, i_out, j_in, j_out) in enumerate(pairs):
        # binary = 0: i clears the region before j enters, binary = 1: the other way round
        add({offset[j] + j_in: 1, offset[i] + i_out: -1, n_t + p: big_m}, headway, np.inf)
        add({offset[i] + i_in: 1, offset[j] + j_out: -1, n_t + p: -big_m}, headway - big_m, np.inf)
    for i in range(n):
        add({makespan: 1, offset[i + 1] - 1: -1}, 0, np.inf)

    A = lil_matrix((len(rows), makespan + 1))
    for r, coefficients in enumerate(rows):
        for column, value in coefficients.items():
            A[r, column] = value
    cost = np.zeros(makespan + 1)
    cost[makespan] = 1
    upper = np.full(makespan + 1, 2 * big_m)
    upper[n_t:makespan] = 1
    integrality = np.zeros(makespan + 1, dtype=int)
    integrality[n_t:makespan] = 1

    start = time.perf_counter()
    res = milp(cost, constraints=LinearConstraint(A.tocsc(), low, high), integrality=integrality,
               bounds=Bounds(np.zeros(makespan + 1), upper), options={"time_limit": time_limit})
    out = {"T": None, "E": None, "optimal": res.status == 0, "gap": res.mip_gap,
           "solve_time": time.perf_counter() - start, "message": res.message}
    if res.x is None:
        return out

    arrival = [res.x[offset[i]:offset[i + 1]] for i in range(n)]
    for i, j, i_in, i_out, j_in, j_out in pairs:
        gap = max(arrival[j][j_in] - arrival[i][i_out], arrival[i][i_in] - arrival[j][j_out])
        if gap < headway - 1e-6:
            # happens when a binary is slightly fractional and big-M lets both orders through
            raise RuntimeError("schedule violates a conflict region")

    profiles = [_vehicle_profile(points[i], arrival[i], speeds[i], dt) for i in range(n)]
    out.update(T=float(res.x[makespan]), profiles=profiles,
               E=sum(_energy(t, v, m, kappa) for (t, v), m, kappa
                     in zip(profiles, scenario.masses, scenario.kappas)))
    return out


def _boundary_speeds(s, length):
    """v_max at the interior points, unless the ramp from or to rest is too short for it."""
    return np.minimum.reduce([np.full(len(s), V_MAX), np.sqrt(2 * A_MAX * s),
                              np.sqrt(2 * BRAKE * np.maximum(length - s, 0.0))])


def _travel_time_bounds(L, v0, v1):
    """Shortest and longest time over a distance L with given end speeds."""
    a, b = A_MAX, BRAKE
    peak = np.sqrt((2 * a * b * L + b * v0 ** 2 + a * v1 ** 2) / (a + b))
    if peak <= V_MAX:
        shortest = (peak - v0) / a + (peak - v1) / b
    else:
        ramps = (V_MAX ** 2 - v0 ** 2) / (2 * a) + (V_MAX ** 2 - v1 ** 2) / (2 * b)
        shortest = (V_MAX - v0) / a + (V_MAX - v1) / b + (L - ramps) / V_MAX

    if L >= v0 ** 2 / (2 * b) + v1 ** 2 / (2 * a) - 1e-12:
        return max(shortest, 0.0), np.inf       # enough room to stop and wait
    valley = np.sqrt(max((a * v0 ** 2 + b * v1 ** 2 - 2 * a * b * L) / (a + b), 0.0))
    return max(shortest, 0.0), (v0 - valley) / b + (v1 - valley) / a


# ---------------------------------------------------------------- speed profiles

def _vehicle_profile(s, arrival, speeds, dt):
    times, values = [], []
    for k in range(len(s) - 1):
        T = float(arrival[k + 1] - arrival[k])
        t, v = _segment_profile(T, float(s[k + 1] - s[k]), float(speeds[k]), float(speeds[k + 1]), dt)
        distance = float(s[k + 1] - s[k])
        if (not np.all(np.isfinite(v)) or not np.all(np.diff(t) > 0) or
                not _within_limits(v, np.diff(t), 1e-5) or
                abs(np.trapezoid(v, t) - distance) > 1e-5 + 1e-8 * distance):
            raise RuntimeError("reconstructed speed, acceleration or distance outside tolerance")
        first = 0 if k == 0 else 1
        times.append(arrival[k] + t[first:])
        values.append(v[first:])
    return np.concatenate(times), np.concatenate(values)


def _unique_times(t, T):
    t = np.unique(t)
    t = t[np.r_[True, np.diff(t) > 1e-11 * max(1.0, T)]]
    t[0], t[-1] = 0.0, T
    return t


def _segment_profile(T, L, v0, v1, dt):
    """Minimise 1/2 int a^2 dt with v piecewise linear in time, distance L and duration T."""
    a, b = A_MAX, BRAKE
    shortest, longest = _travel_time_bounds(L, v0, v1)
    if not shortest - 1e-6 <= T <= longest + 1e-6:
        raise RuntimeError("segment duration outside the reachable range")

    # fastest and slowest speed curves, and the times where they bend
    def fastest(t):
        return np.minimum.reduce([np.full_like(t, V_MAX), v0 + a * t, v1 + b * (T - t)])

    def slowest(t):
        return np.maximum.reduce([np.zeros_like(t), v0 - b * t, v1 - a * (T - t)])

    knots = [0.0, T]
    for lines in ([(0, V_MAX), (a, v0), (-b, v1 + b * T)], [(0, 0), (-b, v0), (a, v1 - a * T)]):
        for i in range(3):
            for j in range(i):
                t = (lines[j][1] - lines[i][1]) / (lines[i][0] - lines[j][0])
                if 1e-12 * max(1.0, T) < t < T - 1e-12 * max(1.0, T):
                    knots.append(t)
    knots = np.unique(knots)

    tol = 1e-6 + 1e-9 * L
    if abs(L - np.trapezoid(fastest(knots), knots)) <= tol:
        t, v = knots, fastest(knots)
    elif abs(L - np.trapezoid(slowest(knots), knots)) <= tol:
        t, v = knots, slowest(knots)
    else:
        v, effort = None, None
        for intervals in (32, 64, 128, 256, 512, 1024):
            grid = _unique_times(np.r_[np.linspace(0.0, T, intervals + 1), knots], T)
            try:
                candidate = _minimum_effort(grid, L, v0, v1, fastest(grid), slowest(grid))
            except RuntimeError:
                if v is None:
                    raise
                break               # keep the profile of the coarser grid
            previous, t, v = effort, grid, candidate
            effort = 0.5 * np.sum(np.diff(v) ** 2 / np.diff(t))
            if previous is not None and abs(effort - previous) <= 1e-7 + 1e-4 * abs(effort):
                break

    samples = max(20, int(np.ceil(T / dt)) + 2)
    fine = _unique_times(np.r_[np.linspace(0.0, T, samples), t], T)
    return fine, np.interp(fine, t, v)


def _minimum_effort(t, L, v0, v1, fastest, slowest):
    T, n, h = t[-1], len(t), np.diff(t)
    w = np.r_[h[0], h[:-1] + h[1:], h[-1]] / 2        # trapezoidal weights, w @ v = distance

    # Without the bounds the optimality conditions are tridiagonal.
    band = np.zeros((3, n - 2))
    band[1] = 1 / h[:-1] + 1 / h[1:]
    if n > 3:
        band[0, 1:] = band[2, :-1] = -1 / h[1:-1]
    rhs = np.zeros(n - 2)
    rhs[0] += v0 / h[0]
    rhs[-1] += v1 / h[-1]
    x = solve_banded((1, 1), band, rhs)
    y = solve_banded((1, 1), band, w[1:-1])
    multiplier = (w[1:-1] @ x - (L - w[0] * v0 - w[-1] * v1)) / (w[1:-1] @ y)
    v = np.r_[v0, x - multiplier * y, v1]
    if _within_limits(v, h, 1e-9):
        return v

    import osqp
    D = diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n), format="csc")
    P = (D.T @ diags(1 / h) @ D).tocsc()
    A = vstack([diags(np.ones(n)), D, csc_matrix((w / T).reshape(1, -1))], format="csc")
    lo, hi = np.zeros(n), np.full(n, V_MAX)
    lo[0] = hi[0] = v0
    lo[-1] = hi[-1] = v1
    lower, upper = np.r_[lo, A_MIN * h, L / T], np.r_[hi, A_MAX * h, L / T]
    d_slow, d_fast = w @ slowest, w @ fastest
    guess = slowest + np.clip((L - d_slow) / max(d_fast - d_slow, 1e-15), 0, 1) * (fastest - slowest)

    def feasible(v):
        return (v is not None and np.all(np.isfinite(v)) and _within_limits(v, h, 1e-6)
                and abs(v[0] - v0) <= 1e-6 and abs(v[-1] - v1) <= 1e-6
                and abs(w @ v - L) <= 1e-6 + 1e-9 * L)

    for eps, iterations in ((1e-9, 200000), (1e-7, 400000)):
        solver = osqp.OSQP()
        solver.setup(P=P, q=np.zeros(n), A=A, l=lower, u=upper, eps_abs=eps, eps_rel=eps,
                     max_iter=iterations, polishing=True, verbose=False)
        solver.warm_start(x=guess)
        res = solver.solve(raise_error=False)
        if res.info.status_val == 1 and eps == 1e-9:
            return np.asarray(res.x)
        if eps > 1e-9 and res.info.status_val in (1, 2) and feasible(res.x):
            return np.asarray(res.x)

    # OSQP can stall on long, nearly stationary segments; use an interior-point solver there.
    import cvxpy as cp
    x = cp.Variable(n)
    problem = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(cp.multiply(1 / np.sqrt(h), cp.diff(x)))),
                         [x >= lo, x <= hi, cp.diff(x) >= A_MIN * h, cp.diff(x) <= A_MAX * h, w @ x == L])
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        pass
    if feasible(x.value):
        return np.asarray(x.value)
    raise RuntimeError("speed-profile QP failed")


def _within_limits(v, h, tol):
    a = np.diff(v) / h
    return min(v) >= -tol and max(v) <= V_MAX + tol and min(a) >= A_MIN - tol and max(a) <= A_MAX + tol


def _energy(t, v, mass, kappa):
    v = np.maximum(v, 0.0)
    gain = 0.5 * mass * np.sum(np.maximum(np.diff(v ** 2, prepend=0.0), 0.0))
    a, b = v[:-1], v[1:]
    cubes = (a ** 3 + a ** 2 * b + a * b ** 2 + b ** 3) / 4       # mean of v^3 for linear v
    return float(gain + kappa * np.sum(cubes * np.diff(t)))
