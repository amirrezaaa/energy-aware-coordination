import numpy as np

from coordination.ordering import conflict_graph_order, pggo
from coordination.scenarios import Scenario
from experiments.verify_results import verify


def test_archived_experiments():
    verify()


def test_disjoint_routes():
    paths = [np.array([[0., y], [40., y]]) for y in (0., 10., 20.)]
    s = Scenario("parallel", paths, [0, 1, 2], np.full(3, 1500.), np.full(3, .4))
    with np.errstate(divide="raise", invalid="raise"):
        order, plan = pggo(s, .7)
    assert sorted(order) == sorted(conflict_graph_order(s)) == [0, 1, 2]
    assert np.isclose(plan.duration, 20)


def test_reconstructed_precedence():
    from baselines.convex import physical_violations
    grid = np.array([0., 1., 2., 3.])
    # Both travel at 1 m/s. Reversing the assigned order violates precedence.
    energy = [np.full(4, 500.)] * 2
    pairs = [(0, 1, (0., 1.), (1., 2.))]
    args = [2 * [grid], energy, [1000., 1000.], pairs]
    assert physical_violations(*args, [0, 1]) == 0
    assert physical_violations(*args, [1, 0]) == 1


def test_upper_fallback_excluded(monkeypatch):
    from baselines import convex
    from experiments.baseline_comparison import convex as evaluate
    s = Scenario("parallel", [np.array([[0., y], [5., y]]) for y in (0., 10.)],
                 [0, 1], np.full(2, 1500.), np.full(2, .4))
    calls = []

    def stub(scenario, lam, grids, pairs, solver, leader):
        calls.append(True)
        if len(calls) == 1:
            raise convex.cp.SolverError("test upper solve")
        return {"t": grids, "E": [np.full_like(grid, 750.) for grid in grids]}

    monkeypatch.setattr(convex, "_solve_socp", stub)
    result = evaluate(s, .7, "mock")
    assert len(calls) == 2 and result["status"] == "excluded fallback"
    assert result["T"] is None and result["E"] is None
