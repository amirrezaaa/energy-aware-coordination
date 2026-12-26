"""Table V: random, conflict-graph and PGGO ordering, with and without local search."""
import argparse
import time

import pandas as pd

from coordination.graph_search import PlanningError
from coordination.local_search import local_search
from coordination.ordering import conflict_graph_order, pggo
from coordination.planner import coordinate
from coordination.scenarios import evaluation_scenario

from .common import RESULTS, add_arguments, random_order, run, selected_cases

LAMBDA = 0.7
RANDOM_ORDERS = 100


def feasible_random_plans(scenario, count, seed, planner):
    """Results of `count` random orders. Orders that cannot be planned are replaced."""
    found = 0
    while found < count:
        order = random_order(scenario.n, seed)
        seed += 1
        start = time.perf_counter()
        try:
            order, plan = planner(order)
        except PlanningError:
            continue
        found += 1
        yield order, plan, time.perf_counter() - start


def evaluate(job):
    n, case = job
    scenario = evaluation_scenario(n, case)
    rows = []

    def add(method, order, plan, runtime):
        T, E = plan.transport_time(), plan.energy()
        rows.append({"N": n, "case": case, "method": method, "T": T, "E": E,
                     "J": scenario.objective(T, E, LAMBDA), "runtime": runtime, "order": order})

    def timed(method, function):
        start = time.perf_counter()
        try:
            order, plan = function()
        except PlanningError as error:
            print(f"N={n} case {case} {method}: {error}")
            return
        add(method, order, plan, time.perf_counter() - start)

    def wcg():
        order = conflict_graph_order(scenario)
        return order, coordinate(scenario, order, LAMBDA)

    def pggo_with_search():
        order, _ = pggo(scenario, LAMBDA)
        return local_search(scenario, order, LAMBDA)

    for result in feasible_random_plans(scenario, RANDOM_ORDERS, 100000 * n + 1000 * case,
                                        lambda order: (order, coordinate(scenario, order, LAMBDA))):
        add("Random", *result)
    timed("WCG", wcg)
    timed("PGGO", lambda: pggo(scenario, LAMBDA))
    for result in feasible_random_plans(scenario, 1, 200000 * n + 1000 * case,
                                        lambda order: local_search(scenario, order, LAMBDA)):
        add("Random+LS", *result)
    timed("PGGO+LS", pggo_with_search)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    path = RESULTS / "ordering_comparison.csv"
    run(evaluate, selected_cases(args), path, args.workers)

    # average over the random orders of a case first, then over the cases
    df = pd.read_csv(path)
    per_case = df.groupby(["method", "N", "case"])[["T", "E", "J", "runtime"]].mean()
    print(per_case.groupby(["method", "N"]).mean().round(3).to_string())


if __name__ == "__main__":
    main()
