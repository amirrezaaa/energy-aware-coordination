"""Plan one scenario and plot the paths and the speed profiles."""
import argparse

import matplotlib.pyplot as plt

from coordination.local_search import local_search
from coordination.ordering import pggo
from coordination.scenarios import evaluation_scenario

from .common import RESULTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-N", type=int, default=10)
    parser.add_argument("--case", type=int, default=1)
    parser.add_argument("--lam", type=float, default=0.7)
    parser.add_argument("--no-search", action="store_true", help="skip the local search")
    args = parser.parse_args()

    scenario = evaluation_scenario(args.N, args.case)
    order, plan = pggo(scenario, args.lam)
    if not args.no_search:
        order, plan = local_search(scenario, order, args.lam)
    T, E = plan.transport_time(), plan.energy()
    print("order:", order)
    print(f"T = {T:.1f} s, E = {E / 1000:.2f} kJ, J = {scenario.objective(T, E, args.lam):.3f}, "
          f"smallest gap at a conflict = {plan.occupancy_margin():.2f} s")

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[1, 1.6])
    for i, path in enumerate(scenario.paths):
        line, = left.plot(*path.T, lw=1)
        right.stairs(plan.velocity[:, i], plan.t, baseline=None, color=line.get_color(), lw=1)
    left.set(aspect="equal", xlabel="x [m]", ylabel="y [m]")
    right.set(xlabel="time [s]", ylabel="speed [m/s]")
    fig.tight_layout()
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / "example.png", dpi=150)
    print("figure:", RESULTS / "example.png")


if __name__ == "__main__":
    main()
