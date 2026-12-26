import numpy as np
import pytest

from coordination.local_search import local_search
from coordination.ordering import conflict_graph_order, pggo
from coordination.planner import coordinate
from coordination.scenarios import Scenario, evaluation_cases, evaluation_scenario

# Values from results/ordering_comparison.csv (lambda = 0.7).
PGGO = [(10, 1, np.float64(53.5), np.float64(26454.131895)), (15, 1, np.float64(68.9), np.float64(35680.792339)), (20, 1, np.float64(63.1), np.float64(34521.358752))]


def test_two_crossing_vehicles():
    q = np.linspace(-20, 20, 1001)
    paths = [np.column_stack([q, 0 * q]), np.column_stack([0 * q, q])]
    scenario = Scenario("crossing", paths, [0, 1], np.array([1500.0, 1500.0]), np.array([0.4, 0.4]))
    fast, slow = (coordinate(scenario, [0, 1], lam) for lam in (1.0, 0.0))
    # 40 m at 2 m/s plus the 12 m conflict region; the sampled crossing point is slightly off centre.
    assert fast.duration == pytest.approx(26.0, abs=0.1)
    assert slow.energy() <= fast.energy() + 1e-6
    assert min(fast.occupancy_margin(), slow.occupancy_margin()) >= -1e-9


def test_scenario_suite():
    cases = evaluation_cases()
    assert len(cases) == 70
    assert all(len(first) + len(second) == n for n, _, first, second in cases)


@pytest.mark.parametrize("n, case, T, E", PGGO)
def test_pggo(n, case, T, E):
    order, plan = pggo(evaluation_scenario(n, case), 0.7)
    assert sorted(order) == list(range(n))
    assert plan.transport_time() == pytest.approx(T)
    assert plan.energy() == pytest.approx(E, rel=1e-8)


@pytest.mark.parametrize("lam", [0.0, 0.7, 1.0])
def test_plan_is_consistent(lam):
    scenario = evaluation_scenario(15, 2)
    order, plan = pggo(scenario, lam)
    assert np.allclose(plan.s[0], 0) and np.allclose(plan.s[-1], scenario.lengths)
    assert np.all(np.diff(plan.s, axis=0) >= 0)
    assert plan.velocity.max() <= 2 + 1e-9
    assert plan.occupancy_margin() >= -1e-6
    # replanning the same order gives the same plan
    assert coordinate(scenario, order, lam).energy() == pytest.approx(plan.energy())


def test_local_search_improves():
    scenario = evaluation_scenario(10, 1)
    start = conflict_graph_order(scenario)
    before = coordinate(scenario, start, 0.7)
    order, after = local_search(scenario, start, 0.7)
    assert sorted(order) == list(range(10))
    J = [scenario.objective(p.duration, p.energy(), 0.7) for p in (before, after)]
    assert J[1] <= J[0]
