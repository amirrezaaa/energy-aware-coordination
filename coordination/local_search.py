"""First-improvement local search over pairwise swaps of the insertion order."""
import random
import zlib

from .graph_search import PlanningError
from .planner import Plan, first_pair


def local_search(scenario, order, lam, max_iterations=14):
    """Improve an order with respect to J_lambda. Returns the final order and its plan.

    A swap of positions i < j leaves the first i vehicles unchanged, so the groups built
    for the current order are reused up to that point.
    """
    order = list(order)
    n = len(order)
    pairs = {}

    def build(new_order, groups):
        groups = list(groups)
        if not groups:
            key = tuple(new_order[:2])
            if key not in pairs:
                pairs[key] = first_pair(scenario, *key, lam)
            groups = [pairs[key]]
        for vehicle in new_order[len(groups) + 1:]:
            groups.append(groups[-1].insert(vehicle, lam))
        return groups

    def cost(groups):
        plan = Plan(groups[-1])
        return scenario.objective(plan.duration, plan.energy(), lam)

    groups = build(order, [])
    best = cost(groups)
    swaps = [(i, j) for i in range(n) for j in range(i + 1, n)]
    # The random stream depends only on the start order and lambda, which makes runs repeatable.
    rng = random.Random(zlib.crc32(repr((tuple(order), round(float(lam), 6), "cost")).encode()))

    for _ in range(max_iterations):
        shuffled = list(swaps)
        rng.shuffle(shuffled)
        for i, j in shuffled:
            trial = list(order)
            trial[i], trial[j] = trial[j], trial[i]
            try:
                trial_groups = build(trial, groups[:max(i - 1, 0)])
            except PlanningError:
                continue
            c = cost(trial_groups)
            if c < best - 1e-12:
                order, groups, best = trial, trial_groups, c
                break
        else:
            break       # local optimum
    return order, Plan(groups[-1])
