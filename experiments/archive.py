"""Read the fixed Table VI inputs and the original closed-loop records."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from coordination.planner import Plan
from nmpc.controller import Settings
from nmpc.simulation import Simulation, reference_states, tracking_metrics

DATA = Path(__file__).resolve().parents[1] / "results"


def archived_simulation(layout, n):
    if layout not in ("intersection", "roundabout") or n not in (10, 25, 40):
        raise ValueError("Archived layouts use 10, 25 or 40 vehicles")
    name = f"{layout}_N{n}"
    with np.load(DATA / "tracking" / (name + ".npz"), allow_pickle=False) as a:
        sc = SimpleNamespace(name=name, n=n, paths=list(a["trajectories"]),
                             masses=a["masses"], kappas=a["kappas"])
        plan = Plan(SimpleNamespace(scenario=sc, positions=a["s_nodes"], vehicles=list(range(n))))
        sim = Simulation(plan, Settings(), a["states"], a["controls"], a["raw_plan_reference"], a["arrivals"])
        np.testing.assert_allclose(a["time"], np.arange(len(sim.states)) * sim.settings.dt)
    return sim


def check_tracking(layout, n):
    """Check original data on active intervals only. This does not solve an NMPC problem."""
    sim = archived_simulation(layout, n)
    x, u, arrival = sim.states, sim.inputs, sim.arrival
    h = sim.settings.dt
    t = h * np.arange(len(x))
    reference = reference_states(sim.plan, t, sim.settings)
    residual = reference - sim.reference
    residual[:, :, 2] = np.angle(np.exp(1j * residual[:, :, 2]))
    np.testing.assert_allclose(residual, 0, atol=1e-8)
    valid = t[:, None] <= arrival + 1e-8
    active = valid[1:]
    np.testing.assert_allclose(x[0, :, 3], 0, atol=1e-9)
    goal = np.array([path[-1] for path in sim.plan.scenario.paths])
    reached = (np.linalg.norm(x[:, :, :2] - goal, axis=2) <= .6) & (np.abs(x[:, :, 3]) <= .15)
    np.testing.assert_array_equal(reached.any(axis=0), np.ones(n, dtype=bool))
    np.testing.assert_allclose(arrival, t[reached.argmax(axis=0)], atol=1e-8)
    psi, v, delta = (x[:-1, :, k] for k in (2, 3, 4))
    predicted = x[:-1] + h * np.stack((v * np.cos(psi), v * np.sin(psi), v * np.tan(delta) / 2,
                                      u[:, :, 0], u[:, :, 1]), axis=-1)
    np.testing.assert_allclose(predicted[active], x[1:][active], rtol=0, atol=1e-9)
    for values, lo, hi in [(x[:, :, 3][valid], 0, 2), (x[:, :, 4][valid], -np.deg2rad(50), np.deg2rad(50)),
                           (u[:, :, 0][active], -4, 4), (u[:, :, 1][active], -.8, .8),
                           ((v ** 2 * np.tan(delta) / 2)[active], -6, 6)]:
        if not np.all((values >= lo - 1e-6) & (values <= hi + 1e-6)):
            raise ValueError(f"{layout} N={n} violates a control or state bound")
    return tracking_metrics(sim)
