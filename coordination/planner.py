"""Incremental coordination for a given insertion order (Algorithm 1)."""
import numpy as np

from .graph_search import GroupProfile, PlanningError, reduced_path
from .parameters import V_MAX


class Group:
    """Coordinated vehicles together with their group trajectory.

    sigma     L-infinity arc length at every breakpoint
    positions progress of each vehicle at the breakpoints, columns in insertion order
    conflicts remaining conflict intervals of the group, measured along sigma
    """

    def __init__(self, scenario, vehicles, sigma, positions, conflicts):
        self.scenario = scenario
        self.vehicles = vehicles
        self.sigma = sigma
        self.positions = positions
        self.conflicts = conflicts
        self._profile = None

    @property
    def profile(self):
        if self._profile is None:
            step = np.diff(self.sigma)[:, None]
            ds = np.diff(self.positions, axis=0)
            beta = np.divide(ds, step, out=np.zeros_like(ds), where=step > 1e-12)
            self._profile = GroupProfile(self.sigma, beta, self.scenario.masses[self.vehicles],
                                         self.scenario.kappas[self.vehicles])
        return self._profile

    @classmethod
    def single(cls, scenario, vehicle):
        s = np.array([0.0, scenario.lengths[vehicle]])
        return cls(scenario, [vehicle], s, s[:, None], _conflicts_of(scenario, vehicle))

    def insert(self, vehicle, lam):
        """Add one vehicle: solve the reduced problem and lift the result."""
        sc = self.scenario
        own = _conflicts_of(sc, vehicle)
        path = reduced_path(
            sc.lengths[vehicle], sc.masses[vehicle], sc.kappas[vehicle], self.profile,
            [c for c in own if c[1] in self.vehicles],
            [c for c in self.conflicts if c[1] == vehicle], lam)
        sigma, positions = _lift(path, self.sigma, self.positions)
        arc = _linf_arc(path)
        conflicts = _along(path[:, 1], arc, self.conflicts) + _along(path[:, 0], arc, own)
        return Group(sc, self.vehicles + [vehicle], sigma, positions, conflicts)


def first_pair(scenario, a, b, lam):
    """Group of the first two vehicles, with a on the x-axis of the reduced problem."""
    pair = Group.single(scenario, b).insert(a, lam)
    # keep everything in insertion order: a first, then b
    conflicts = sorted(pair.conflicts, key=lambda c: c[0] != a)
    return Group(scenario, [a, b], pair.sigma, pair.positions[:, ::-1], conflicts)


def _conflicts_of(scenario, vehicle):
    return [c for c in scenario.conflicts if c[0] == vehicle]


def _linf_arc(path):
    return np.r_[0.0, np.cumsum(np.max(np.abs(np.diff(path, axis=0)), axis=1))]


def _along(progress, arc, conflicts):
    """Express conflict intervals in the arc length of a reduced path."""
    def project(q):
        # Intervals may reach beyond the path; keep the overshoot so that the path
        # cannot slide along the edge of the forbidden region.
        if q <= progress[0]:
            return float(arc[0] + (q - progress[0]))
        if q >= progress[-1]:
            return float(arc[-1] + (q - progress[-1]))
        k = int(np.searchsorted(progress, q, side="left"))
        dp = progress[k] - progress[k - 1]
        if dp < 1e-12:
            return float(arc[k])
        t = (q - progress[k - 1]) / dp
        return float(arc[k - 1] + t * (arc[k] - arc[k - 1]))

    return [(i, j, project(a), project(b), k) for i, j, a, b, k in conflicts]


def _lift(path, sigma, positions):
    """Map a reduced path back to all vehicles, keeping every inherited breakpoint."""
    path = np.maximum.accumulate(path, axis=0)
    arc = _linf_arc(path)
    keep = np.r_[True, np.diff(arc) > 0]
    path, arc = path[keep], arc[keep]

    new_sigma, new_positions = [], []
    for k in range(len(path) - 1):
        (x0, y0), (x1, y1) = path[k], path[k + 1]
        if y1 > y0:
            inner = sigma[np.searchsorted(sigma, y0, side="right"):np.searchsorted(sigma, y1, side="left")]
            y = np.r_[y0, inner, y1]
            t = (y - y0) / (y1 - y0)
        else:
            y, t = np.array([y0, y1]), np.array([0.0, 1.0])
        x = x0 + t * (x1 - x0)
        s = arc[k] + t * (arc[k + 1] - arc[k])
        x[-1], s[-1] = x1, arc[k + 1]
        rows = np.column_stack([np.interp(y, sigma, column) for column in positions.T] + [x])
        first = 0 if k == 0 else 1      # consecutive edges share a vertex
        new_sigma.append(s[first:])
        new_positions.append(rows[first:])

    new_sigma, new_positions = np.concatenate(new_sigma), np.concatenate(new_positions)
    step = np.diff(new_sigma)
    if np.any(step < 0):
        raise PlanningError("breakpoints too close to separate")
    # An inherited breakpoint can coincide with a vertex up to rounding.
    keep = np.r_[step > 0, True]
    return new_sigma[keep], new_positions[keep]


class Plan:
    """Reference motion of all vehicles for one insertion order."""

    def __init__(self, group):
        scenario = group.scenario
        self.scenario = scenario
        s = np.empty_like(group.positions)
        s[:, group.vehicles] = group.positions
        self.s = np.maximum.accumulate(s, axis=0)       # progress at the breakpoints
        ds = np.diff(self.s, axis=0)
        step = ds.max(axis=1)
        self.beta = np.divide(ds, step[:, None], out=np.zeros_like(ds), where=step[:, None] > 1e-12)
        self.t = np.r_[0.0, np.cumsum(step / V_MAX)]    # Proposition 1

    @property
    def duration(self):
        return float(self.t[-1])

    @property
    def velocity(self):
        return self.beta * V_MAX

    def transport_time(self, dt=0.1):
        """Arrival of the last vehicle on the sampling grid of the controller."""
        grid = np.arange(int(self.duration / dt) + 51) * dt
        keep = np.r_[np.diff(self.t) > 0, True]
        arrival = 0
        for i, length in enumerate(self.scenario.lengths):
            progress = np.interp(grid, self.t[keep], self.s[keep, i])
            arrival = max(arrival, int(np.argmax(progress >= length - 1e-3)))
        return arrival * dt

    def occupancy_margin(self):
        """Smallest time gap between two vehicles using the same conflict region [s].

        Negative if both are inside at the same time.
        """
        window = {}
        for i, _, start, end, k in self.scenario.conflicts:
            s = self.s[:, i]
            window.setdefault(k, []).append((self._leaves(s, max(start, 0.0)), self._reaches(s, end)))
        gaps = [max(b[0] - a[1], a[0] - b[1]) for a, b in window.values()]
        return min(gaps, default=float("inf"))

    def _reaches(self, s, q):
        """First time at which progress q is reached."""
        k = int(np.argmax(s >= q - 1e-9))
        if k == 0 or s[k] - s[k - 1] <= 1e-9:
            return float(self.t[k])
        u = min(max((q - s[k - 1]) / (s[k] - s[k - 1]), 0.0), 1.0)
        return float(self.t[k - 1] + u * (self.t[k] - self.t[k - 1]))

    def _leaves(self, s, q):
        """Last time at progress q, so that waiting in front of a region is not counted."""
        k = int(np.searchsorted(s, q + 1e-9, side="right"))
        if k in (0, len(s)):
            return float(self.t[min(k, len(s) - 1)])
        u = min(max((q - s[k - 1]) / (s[k] - s[k - 1]), 0.0), 1.0)
        return float(self.t[k - 1] + u * (self.t[k] - self.t[k - 1]))

    def energy(self):
        """Energy surrogate [J]: positive kinetic-energy changes and drag work."""
        return sum(self.energy_terms())

    def energy_terms(self):
        return energy_surrogate(self.s, self.velocity, self.scenario.masses, self.scenario.kappas)


def energy_surrogate(s, velocity, masses, kappas):
    ds = np.diff(s, axis=0)
    # skip segments of rounding length, which would count as a stop and restart
    moving = ds.max(axis=1) > 1e-9 * max(1.0, float(np.max(s)))
    kinetic = 0.5 * masses * velocity[moving] ** 2
    gain = np.maximum(np.diff(kinetic, axis=0, prepend=np.zeros((1, len(masses)))), 0.0).sum()
    drag = (kappas * velocity ** 2 * ds).sum()
    return float(gain), float(drag)


def coordinate(scenario, order, lam):
    """Plan all vehicles in the given insertion order."""
    group = first_pair(scenario, order[0], order[1], lam)
    for vehicle in order[2:]:
        group = group.insert(vehicle, lam)
    return Plan(group)
