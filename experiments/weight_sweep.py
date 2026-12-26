"""Figs. 3 and 4: effect of lambda and of the insertion order for the nominal 20-vehicle scenario."""
import argparse
import random

import numpy as np

from coordination.planner import coordinate
from coordination.scenarios import nominal_scenario

from .common import RESULTS, run

N = 20
ORDERS = 101


def evaluate(lam):
    scenario = nominal_scenario(N)
    rng = random.Random(88888)      # same orders for every lambda
    rows = []
    for k in range(ORDERS):
        plan = coordinate(scenario, rng.sample(range(N), N), lam)
        rows.append({"lambda": lam, "order": k, "T": plan.duration, "E": plan.energy()})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(evaluate, [round(x, 1) for x in np.linspace(0, 1, 11)], RESULTS / "weight_sweep.csv", args.workers)


if __name__ == "__main__":
    main()
