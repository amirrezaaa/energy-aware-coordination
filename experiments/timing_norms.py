"""Table IV: L2 instead of L-infinity normalisation on the same coordination trajectory."""
import numpy as np
import pandas as pd

from coordination.ordering import pggo
from coordination.parameters import V_MAX
from coordination.planner import energy_surrogate
from coordination.scenarios import FLEET_SIZES, nominal_scenario

from .common import RESULTS


def main():
    rows = []
    for n in FLEET_SIZES:
        scenario = nominal_scenario(n)
        for lam in (0.0, 0.7, 1.0):
            _, plan = pggo(scenario, lam)
            T, E = plan.duration, plan.energy()
            J = scenario.objective(T, E, lam)

            ds = np.diff(plan.s, axis=0)
            step = np.linalg.norm(ds, axis=1)
            velocity = V_MAX * np.divide(ds, step[:, None], out=np.zeros_like(ds), where=step[:, None] > 1e-12)
            T2 = step.sum() / V_MAX
            E2 = sum(energy_surrogate(plan.s, velocity, scenario.masses, scenario.kappas))
            J2 = scenario.objective(T2, E2, lam)
            rows.append({"N": n, "lambda": lam, "T": T, "E": E, "J": J, "T_L2": T2, "E_L2": E2, "J_L2": J2,
                         "dT": 100 * (T2 / T - 1), "dE": 100 * (E2 / E - 1), "dJ": 100 * (J2 / J - 1)})
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "timing_norms.csv", index=False)
    print(df.groupby("lambda")[["dT", "dE", "dJ"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
