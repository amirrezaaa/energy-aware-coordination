"""Closed-loop tracking of a plan, one NMPC per vehicle."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.interpolate import CubicSpline

from coordination.scenarios import arc_length

from .controller import Settings, solve, step

GOAL_TOLERANCE = 0.6    # [m]
STOP_SPEED = 0.15       # [m/s]


@dataclass
class Simulation:
    plan: object
    settings: Settings
    states: np.ndarray      # (step, vehicle, state)
    inputs: np.ndarray
    reference: np.ndarray
    arrival: np.ndarray


def reference_states(plan, times, cfg):
    """Path position, heading, planned speed and feed-forward steering angle at the given times."""
    keep = np.r_[np.diff(plan.t) > 1e-12, True]
    t, s = plan.t[keep], plan.s[keep]
    speed = np.diff(s, axis=0) / np.diff(t)[:, None]
    segment = np.clip(np.searchsorted(t, times, side="right") - 1, 0, len(speed) - 1)

    ref = np.empty((len(times), plan.scenario.n, 5))
    for i, path in enumerate(plan.scenario.paths):
        arc, first = np.unique(arc_length(path), return_index=True)
        x, y = CubicSpline(arc, path[first, 0]), CubicSpline(arc, path[first, 1])
        q = np.interp(times, t, s[:, i])
        dx, dy = x(q, 1), y(q, 1)
        curvature = (dx * y(q, 2) - dy * x(q, 2)) / np.maximum(dx ** 2 + dy ** 2, 1e-12) ** 1.5
        v = np.where((times >= t[-1] - 1e-10) | (q >= arc[-1] - 1e-8), 0.0, speed[segment, i])
        ref[:, i] = np.column_stack([x(q), y(q), np.arctan2(dy, dx), v, np.arctan(cfg.wheelbase * curvature)])
    return ref


def simulate(plan, settings=None, progress=False):
    cfg = settings or Settings()
    n, H = plan.scenario.n, cfg.horizon
    steps = int(np.ceil((plan.duration + max(20.0, 0.35 * plan.duration)) / cfg.dt))
    ref = reference_states(plan, np.arange(steps + H + 1) * cfg.dt, cfg)
    goals = [path[-1] for path in plan.scenario.paths]

    X, U = np.zeros((steps + 1, n, 5)), np.zeros((steps, n, 2))
    X[0] = ref[0]
    X[0, :, 3] = 0.0
    arrival = np.full(n, np.nan)
    solution, last_input = [None] * n, np.zeros((n, 2))
    for k in range(steps):
        if not np.any(np.isnan(arrival)):
            steps = k
            break
        for i in range(n):
            if np.isnan(arrival[i]):
                solution[i] = solve(X[k, i], ref[k:k + H + 1, i], solution[i], last_input[i], cfg)
                U[k, i] = last_input[i] = solution[i][0]
            X[k + 1, i] = step(X[k, i], U[k, i], cfg)
            if (np.isnan(arrival[i]) and np.linalg.norm(X[k + 1, i, :2] - goals[i]) <= GOAL_TOLERANCE
                    and abs(X[k + 1, i, 3]) <= STOP_SPEED):
                arrival[i] = (k + 1) * cfg.dt
        if progress and (k + 1) % 100 == 0:
            print(f"  t = {(k + 1) * cfg.dt:.0f} s, {np.sum(~np.isnan(arrival))}/{n} vehicles arrived", flush=True)
    if not np.all(np.isfinite(arrival)):
        raise RuntimeError("Not all vehicles reached the goal before the simulation ended")
    return Simulation(plan, cfg, X[:steps + 1], U[:steps], ref[:steps + 1], arrival)


def tracking_metrics(sim):
    """The quantities of Table VI."""
    plan, h = sim.plan, sim.settings.dt
    masses, kappas = plan.scenario.masses, plan.scenario.kappas
    times = np.arange(len(sim.states)) * h
    driving = times[:, None] <= sim.arrival + 1e-9
    error = np.linalg.norm(sim.states[:, :, :2] - sim.reference[:, :, :2], axis=2)[driving]

    v = np.maximum(sim.states[:, :, 3], 0.0)
    controlled = times[:-1, None] < sim.arrival - 1e-9
    gain = np.sum(0.5 * masses * np.maximum(np.diff(v ** 2, axis=0), 0.0) * controlled)
    drag = np.sum(h * kappas * v[:-1] ** 3 * controlled)

    planned_time, planned_energy = plan.duration, plan.energy()
    time_difference = np.max(sim.arrival) - planned_time
    return {"position_rmse": float(np.sqrt(np.mean(error ** 2))),
            "position_max": float(np.max(error)),
            "time_difference": float(time_difference),
            "time_difference_pct": float(100 * time_difference / planned_time),
            "energy_difference_pct": float(100 * ((gain + drag) / planned_energy - 1)),
            "min_distance": min_distance(sim)}


def min_distance(sim):
    """Smallest centre distance between two vehicles that are both still driving."""
    best = np.inf
    for i, j in combinations(range(len(sim.arrival)), 2):
        last = int(round(min(sim.arrival[i], sim.arrival[j]) / sim.settings.dt))
        d = sim.states[:last + 1, i, :2] - sim.states[:last + 1, j, :2]
        change = np.diff(d, axis=0)
        # closest point on the straight line between two samples
        u = -np.sum(d[:-1] * change, axis=1) / np.maximum(np.sum(change ** 2, axis=1), 1e-15)
        best = min(best, np.linalg.norm(d[:-1] + np.clip(u, 0, 1)[:, None] * change, axis=1).min())
    return float(best)
