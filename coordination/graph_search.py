"""Energy-aware graph search (EAGS) for one two-dimensional reduced problem.

x is the progress of the vehicle being added and y the progress of the group that is
already coordinated. Conflicts are rectangles that the path must not enter.
"""
import heapq
from bisect import bisect_left

import numpy as np

from .parameters import V_MAX


class PlanningError(RuntimeError):
    """The reduced problem has no monotone collision-free path."""


def _crosses(x0, y0, x1, y1, rect):
    """True if the segment passes through the interior of the rectangle."""
    left, bottom, right, top = rect
    dx, dy = x1 - x0, y1 - y0
    u0, u1 = 0.0, 1.0
    for p, q in ((-dx, x0 - left), (dx, right - x0), (-dy, y0 - bottom), (dy, top - y0)):
        if abs(p) < 1e-15:
            if q < 0:
                return False
            continue
        t = q / p
        if p < 0:
            u0 = max(u0, t)
        else:
            u1 = min(u1, t)
        if u0 > u1:
            return False
    if u0 >= u1:
        return False
    xm = x0 + (u0 + u1) * 0.5 * dx
    ym = y0 + (u0 + u1) * 0.5 * dy
    return left < xm < right and bottom < ym < top


def _visibility_graph(end, rects):
    """Vertices, monotone visible edges, and a topological order of the vertices."""
    nodes, seen = [], set()
    corners = [(x, y) for x0, y0, x1, y1 in rects for x in (x0, x1) for y in (y0, y1)]
    for x, y in [(0.0, 0.0), end] + corners:
        key = (round(x, 10), round(y, 10))
        if key not in seen:
            seen.add(key)
            nodes.append((x, y))

    edges = [[] for _ in nodes]
    incoming = [0] * len(nodes)
    for i, (xi, yi) in enumerate(nodes):
        for j, (xj, yj) in enumerate(nodes):
            dx, dy = xj - xi, yj - yi
            if i == j or dx < -1e-9 or dy < -1e-9 or (dx <= 1e-12 and dy <= 1e-12):
                continue
            xlo, xhi = (xi, xj) if xi < xj else (xj, xi)
            ylo, yhi = (yi, yj) if yi < yj else (yj, yi)
            for r in rects:
                if xhi <= r[0] or xlo >= r[2] or yhi <= r[1] or ylo >= r[3]:
                    continue
                if _crosses(xi, yi, xj, yj, r):
                    break
            else:
                edges[i].append(j)
                incoming[j] += 1

    def key(i):
        x, y = nodes[i]
        return x + y, x, y, i

    order = []
    ready = [key(i) for i, k in enumerate(incoming) if k == 0]
    heapq.heapify(ready)
    while ready:
        i = heapq.heappop(ready)[-1]
        order.append(i)
        for j in edges[i]:
            incoming[j] -= 1
            if incoming[j] == 0:
                heapq.heappush(ready, key(j))
    if len(order) < len(nodes):
        # the 1e-9 tolerance above can close a cycle between nearly equal vertices
        order = sorted(range(len(nodes)), key=key)
    return nodes, edges, order


def _rectangles(x_intervals, y_intervals):
    xs = {k: (a, b) for _, _, a, b, k in x_intervals}
    ys = {k: (a, b) for _, _, a, b, k in y_intervals}
    rects = []
    for k in set(xs) & set(ys):
        (x0, x1), (y0, y1) = sorted(xs[k]), sorted(ys[k])
        rects.append((x0, y0, x1, y1))
    return rects


def reduced_path(length, mass, kappa, group, x_intervals, y_intervals, lam):
    """Minimum-cost path from (0, 0) to (length, group.length).

    A search state is a vertex together with the velocity of the incoming edge. Edge
    costs follow (16) and (17), so the path cost equals the weighted time-energy
    objective of the lifted trajectory.
    """
    L0 = max(length, group.length)
    E0 = 0.5 * (mass + group.max_effective_mass) * V_MAX ** 2
    nodes, edges, order = _visibility_graph((float(length), float(group.length)),
                                            _rectangles(x_intervals, y_intervals))

    start = (0, (0.0, 0.0))
    cost = {start: 0.0}
    velocity = {start: (0.0, 0.0)}
    previous = {}
    states = {0: [start]}

    for i in order:
        if i not in states:
            continue
        x, y = nodes[i]
        jump = group.jump_at(y)

        outgoing = []
        for j in edges[i]:
            dx, dy = max(nodes[j][0] - x, 0.0), max(nodes[j][1] - y, 0.0)
            step = max(dx, dy)
            vx, vy = V_MAX * dx / step, V_MAX * dy / step
            fixed = kappa * vx * vx * dx
            if dy > 0:
                fixed += vy * vy * group.energy_between(y, nodes[j][1])
            state = (j, (round(vx, 6), round(vy, 6)))
            outgoing.append((state, vx, vy, fixed, lam * (step / L0)))

        for state in states[i]:
            ux, uy = velocity[state]
            for new, vx, vy, fixed, time_cost in outgoing:
                energy = 0.5 * mass * max(vx * vx - ux * ux, 0.0) + jump(vy * vy, uy * uy) + fixed
                c = cost[state] + time_cost + (1 - lam) * energy / E0
                if c < cost.get(new, float("inf")):
                    if new not in cost:
                        states.setdefault(new[0], []).append(new)
                        velocity[new] = (vx, vy)
                    cost[new] = c
                    previous[new] = state

    final = [s for s in cost if s[0] == 1]
    if not final:
        raise PlanningError("no monotone path through the reduced space")
    state = min(final, key=cost.get)
    path = [nodes[state[0]]]
    while state != start:
        state = previous[state]
        path.append(nodes[state[0]])
    return np.array(path[::-1])


class GroupProfile:
    """Speed profile of the coordinated vehicles along the group trajectory.

    sigma: L-infinity arc length of the breakpoints.
    beta:  relative velocity factors, one row per segment and one column per vehicle.
    """

    def __init__(self, sigma, beta, masses, kappas):
        self.sigma = sigma
        self.length = float(sigma[-1])
        clipped = np.clip(beta, 0.0, 1.0)
        self.mb2 = clipped ** 2 * masses
        self.effective_mass = self.mb2.sum(axis=1)
        self.effective_kappa = (clipped ** 3 * kappas).sum(axis=1)
        # Segments of rounding length have beta = 0; they count with the full group mass.
        # This only affects the scaling E0 of the reduced problem.
        effective = (beta ** 2 * masses).sum(axis=1)
        self.max_effective_mass = float(np.max(np.where(effective > 1e-12, effective, np.sum(masses))))
        rises = 0.5 * (np.maximum(np.diff(clipped ** 2, axis=0), 0.0) * masses).sum(axis=1)
        self.P = np.r_[0.0, np.cumsum(rises)]                                    # (14)
        self.W = np.r_[0.0, np.cumsum(self.effective_kappa * np.diff(sigma))]    # (15)
        # breakpoints closer than this to a vertex are treated as lying on it
        self.tol = 1e-9 * max(1.0, self.length)

    def _segment(self, q, side):
        if side == "right":
            k = np.searchsorted(self.sigma, q + self.tol, side="right") - 1
        else:
            k = np.searchsorted(self.sigma, q - self.tol, side="left") - 1
        return min(max(int(k), 0), len(self.sigma) - 2)

    def _drag(self, q):
        k = self._segment(q, "right")
        return self.W[k] + self.effective_kappa[k] * (q - self.sigma[k])

    def energy_between(self, a, b):
        """Energy at unit group speed from breakpoints strictly inside (a, b), plus drag."""
        lo = max(int(np.searchsorted(self.sigma, a + self.tol, side="right")), 1)
        hi = min(int(np.searchsorted(self.sigma, b - self.tol, side="left")), len(self.sigma) - 1)
        jumps = self.P[hi - 1] - self.P[lo - 1] if hi > lo else 0.0
        return float(jumps) + float(self._drag(b) - self._drag(a))

    def jump_at(self, q):
        """Kinetic energy the group gains at q, as a function of the squared speeds (new, old).

        On a breakpoint, vehicle i gains energy only if its old/new ratio of beta^2 is below
        new/old. Sorting by that ratio reduces the sum over vehicles to a table lookup.
        """
        after, before = self._segment(q, "right"), self._segment(q, "left")
        if after == before:
            m = float(self.effective_mass[after])
            return lambda new, old: 0.5 * m * (new - old) if new > old else 0.0

        moving = self.mb2[after] > 0
        a, b = self.mb2[after][moving], self.mb2[before][moving]
        order = np.argsort(b / a, kind="stable")
        ratio = (b / a)[order].tolist()
        sum_a = np.r_[0.0, np.cumsum(a[order])].tolist()
        sum_b = np.r_[0.0, np.cumsum(b[order])].tolist()

        def gain(new, old):
            if new <= 0:
                return 0.0
            k = len(ratio) if old <= 0 else bisect_left(ratio, new / old)
            return 0.5 * (new * sum_a[k] - old * sum_b[k])
        return gain
