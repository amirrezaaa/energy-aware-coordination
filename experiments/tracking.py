"""Table VI: closed-loop NMPC tracking of the planned motion (lambda = 0.7, PGGO order)."""
import argparse

import numpy as np

from coordination.ordering import pggo
from coordination.scenarios import nominal_scenario, roundabout_scenario
from nmpc.simulation import simulate, tracking_metrics

from .common import RESULTS
from .archive import archived_simulation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", nargs="?", choices=["intersection", "roundabout"], default="intersection")
    parser.add_argument("-N", type=int, nargs="+", default=[10, 25, 40])
    parser.add_argument("--paper-plan", action="store_true", help="use the archived Table VI reference plan")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)

    for n in args.N:
        if args.paper_plan:
            plan = archived_simulation(args.layout, n).plan
            scenario = plan.scenario
        else:
            scenario = nominal_scenario(n, straight_exits=True) if args.layout == "intersection" else roundabout_scenario(n)
            _, plan = pggo(scenario, 0.7)
        print(f"{scenario.name}: planned duration {plan.duration:.2f} s")
        sim = simulate(plan, progress=True)
        for name, value in tracking_metrics(sim).items():
            print(f"  {name:22s}{value:8.3f}")
        np.savez_compressed(RESULTS / f"tracking_{scenario.name}.npz", states=sim.states, inputs=sim.inputs,
                            reference=sim.reference, arrival=sim.arrival)


if __name__ == "__main__":
    main()
