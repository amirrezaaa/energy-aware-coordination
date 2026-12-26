"""Test scenarios: which paths are occupied, where the vehicles start, and their conflicts."""
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .intersection_paths import intersection_paths
from .parameters import CONFLICT_SIZE, FOLLOWER_OFFSET, KAPPA, MASS, PATH_SAMPLES, V_MAX

SUITE_SEED = 88888
FLEET_SIZES = (10, 15, 20, 25, 30, 35, 40)
ROUNDABOUT_FILE = Path(__file__).resolve().parent.parent / "data" / "roundabout_paths.npz"

# Paths with the most conflict points. Used for the nominal scenarios below 20 vehicles
# and for the paths that get a second vehicle above 20.
CENTRAL_PATHS = [6, 11, 16, 1, 18, 13, 3, 8, 2, 7, 12, 0, 5, 15, 17]


@dataclass
class Scenario:
    name: str
    paths: list                # (n, 2) array per vehicle
    path_ids: list             # which of the 20 predefined paths each vehicle follows
    masses: np.ndarray
    kappas: np.ndarray
    conflicts: list = field(default_factory=list)   # (i, j, start, end, conflict id)

    def __post_init__(self):
        self.lengths = [float(arc_length(p)[-1]) for p in self.paths]
        if not self.conflicts:
            self.conflicts = conflict_intervals(self.paths)

    @property
    def n(self):
        return len(self.paths)

    @property
    def T0(self):
        return max(self.lengths) / V_MAX

    @property
    def E0(self):
        return 0.5 * float(np.sum(self.masses)) * V_MAX ** 2

    def objective(self, T, E, lam):
        return lam * T / self.T0 + (1 - lam) * E / self.E0


# ---------------------------------------------------------------- geometry

def arc_length(path):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])


def resample(path, n):
    """Resample a polyline to n points with equal spacing."""
    s = arc_length(path)
    keep = np.concatenate([[True], np.diff(s) > 1e-12])
    s, path = s[keep], path[keep]
    grid = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(grid, s, path[:, 0]), np.interp(grid, s, path[:, 1])])


def _direction(a, b):
    return (b - a) / np.linalg.norm(b - a)


def follower_path(path, offset, n, exit_direction=None):
    """Same path, extended by `offset` at both ends, for the second vehicle on it."""
    start = path[0] - offset * _direction(path[0], path[1])
    if exit_direction is None:
        exit_direction = _direction(path[-2], path[-1])
    end = path[-1] + offset * np.asarray(exit_direction)
    return resample(np.vstack([start, path, end]), n)


def move_start_back(path, distance, n):
    start = path[0] - distance * _direction(path[0], path[1])
    return resample(np.vstack([start, path]), n)


def crossing_points(path_a, path_b, tol=0.5, min_distance=2.0):
    """Points where two sampled paths come within tol, thinned to min_distance."""
    near = cKDTree(path_b).query_ball_point(path_a, tol)
    mid = [(path_a[i] + path_b[j]) / 2 for i, js in enumerate(near) for j in js]
    if not mid:
        return []
    points = []
    for p in np.unique(mid, axis=0):
        if all(np.linalg.norm(p - q) > min_distance for q in points):
            points.append(p)
    return points


def conflict_intervals(paths, size=CONFLICT_SIZE):
    """Arc-length interval of every conflict region, once for each of the two vehicles.

    Returns tuples (i, j, start, end, k): vehicle i occupies conflict k with vehicle j
    between start and end. The start may be negative when the region already covers the
    beginning of the path; the end is cut at the end of the path.
    """
    points = [(i, j, p) for i in range(len(paths)) for j in range(i + 1, len(paths))
              for p in crossing_points(paths[i], paths[j])]
    intervals = []
    for i, path in enumerate(paths):
        s = arc_length(path)
        for k, (a, b, p) in enumerate(points):
            if i not in (a, b):
                continue
            centre = s[np.argmin(np.linalg.norm(path - p, axis=1))]
            intervals.append((i, b if i == a else a,
                              float(centre - size / 2), float(min(s[-1], centre + size / 2)), k))
    return intervals


# ---------------------------------------------------------------- scenarios

def _intersection(name, first, second=(), setbacks=None, n=PATH_SAMPLES, exits=None):
    """first: paths with one vehicle each; second: paths that get another one behind it."""
    exits = exits or {}
    base = intersection_paths(n)
    path_ids = list(first) + list(second)
    paths = [base[p] for p in first] + [follower_path(base[p], FOLLOWER_OFFSET, n, exits.get(p)) for p in second]
    if setbacks is not None:
        paths = [move_start_back(path, setbacks[p], n) for path, p in zip(paths, path_ids)]
    return Scenario(name, paths, path_ids, MASS[path_ids], KAPPA[path_ids])


def evaluation_cases(seed=SUITE_SEED):
    """The 70 evaluation cases as (N, case number, single paths, paths with a second vehicle)."""
    rng = random.Random(seed)
    cases = []
    for n in (10, 15, 25, 30, 35):
        used = set()
        while len(used) < 10:
            chosen = tuple(sorted(rng.sample(range(20), n if n < 20 else n - 20)))
            if chosen in used:
                continue
            used.add(chosen)
            if n < 20:
                cases.append((n, len(used), list(chosen), []))
            else:
                cases.append((n, len(used), list(range(20)), list(chosen)))
    # With 20 and 40 vehicles every path is used equally, so only the start positions vary.
    for case in range(1, 11):
        cases.append((20, case, list(range(20)), []))
        cases.append((40, case, list(range(20)), list(range(20))))
    return sorted(cases, key=lambda c: c[:2])


def evaluation_scenario(n, case, seed=SUITE_SEED):
    first, second = next(c[2:] for c in evaluation_cases(seed) if c[:2] == (n, case))
    setbacks = None
    if n in (20, 40) and case > 1:
        setbacks = np.random.default_rng(np.random.SeedSequence([seed, n, case])).uniform(0.0, 6.0, 20)
    return _intersection(f"N{n}_{case:02d}", first, second, setbacks)


def nominal_scenario(n, straight_exits=False):
    """One fixed scenario per fleet size (Sections VI-A, VI-B and VI-E).

    straight_exits: second vehicles on paths 2 and 3 (counted from 0) leave along the
    horizontal lane, as in Fig. 2(a). Used for the tracking runs; only matters for n = 40.
    """
    if n < 20:
        return _intersection(f"nominal_N{n}", CENTRAL_PATHS[:n])
    second = range(20) if n == 40 else CENTRAL_PATHS[:n - 20]
    exits = {2: (1.0, 0.0), 3: (1.0, 0.0)} if straight_exits else None
    return _intersection(f"nominal_N{n}", range(20), second, exits=exits)


def roundabout_scenario(n, samples=PATH_SAMPLES):
    """Roundabout with 4 approaches and 5 lanes; vehicles are spread evenly over the approaches."""
    with np.load(ROUNDABOUT_FILE) as data:
        stored, masses, kappas = data["paths"], data["masses"], data["kappas"]
        # position 1 is the front vehicle on a route, 2 the one behind it
        index = {key: k for k, key in enumerate(zip(data["route"].tolist(), data["position"].tolist()))}
    order = [5 * arm + lane for lane in range(5) for arm in range(4)]
    first, second = order[:min(n, 20)], order[:max(n - 20, 0)]
    chosen = [index[p, 1] for p in first] + [index[p, 2] for p in second]
    return Scenario(f"roundabout_N{n}", [resample(stored[k], samples) for k in chosen],
                    first + second, masses[chosen], kappas[chosen])
