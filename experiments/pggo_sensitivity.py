"""Change of J when one PGGO parameter is varied by 10 %, without local search."""
import argparse

import pandas as pd

from coordination.ordering import pggo
from coordination.parameters import PGGO_WEIGHTS
from coordination.scenarios import evaluation_scenario

from .common import RESULTS, add_arguments, run, selected_cases

LAMBDA = 0.7


def evaluate(job):
    n, case = job
    scenario = evaluation_scenario(n, case)

    def result(weights):
        order, plan = pggo(scenario, LAMBDA, weights)
        return order, scenario.objective(plan.transport_time(), plan.energy(), LAMBDA)

    nominal_order, nominal = result({})
    rows = []
    for name, value in PGGO_WEIGHTS.items():
        for factor in (0.9, 1.1):
            order, J = result({name: factor * value})
            rows.append({"N": n, "case": case, "parameter": name, "factor": factor, "J": J,
                         "dJ": 100 * (J / nominal - 1), "order_changed": order != nominal_order})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    path = RESULTS / "pggo_sensitivity.csv"
    run(evaluate, selected_cases(args), path, args.workers)
    df = pd.read_csv(path)
    # Section VI excludes the two unshifted cases used during parameter selection.
    df = df.loc[~(df.N.isin([20, 40]) & (df.case == 1))]
    print(f"Held-out perturbations: {len(df)}")
    if len(df):
        print(f"Mean absolute change: {df.dJ.abs().mean():.3f}%")
    print(df.groupby(["parameter", "factor"])[["dJ", "order_changed"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
