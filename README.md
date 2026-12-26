# Energy- and Time-Efficient Multi-Vehicle Trajectory Planning Using Augmented DAG Search in Configuration Space

Amirreza Akbari, Galina Sidorenko and Johan Thunberg

The code coordinates vehicles on fixed paths through an intersection or roundabout. Each insertion solves a two-dimensional visibility-graph problem between a new vehicle and the coordinated group. The parameter `lambda` sets the weight of travel time. The energy surrogate combines positive kinetic-energy increments and aerodynamic work.

## Check the numerical results

The following commands use the saved results. Run them from the directory containing this file in a Python 3.11 environment. They do not run local search, solve a baseline optimization problem or simulate the controller.

```sh
python -m pip install numpy scipy pandas matplotlib
python -m experiments.verify_results
python -m experiments.plot_baselines --folder results
```

The first module prints the table summaries and checks the comparisons in Section VI. It reconstructs the six reference trajectories from their progress nodes, checks the recorded states and inputs against the vehicle dynamics and bounds, and recomputes Table VI. The second module creates the comparison plots in `output/`. The plot formatting differs from the typeset figures.

For the full environment, tests and a short planning example, run

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m experiments.example -N 10 --case 1 --no-search
```

New SOCP runs use MOSEK by default and require a valid licence. The tests do not require a solver licence. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for units, run provenance, solver limitations and numerical differences.

## Run the planner

```python
from coordination.scenarios import evaluation_scenario
from coordination.ordering import pggo
from coordination.local_search import local_search

scenario = evaluation_scenario(10, 1)
order, plan = pggo(scenario, 0.7)
order, plan = local_search(scenario, order, 0.7)
print(plan.duration, plan.transport_time(), plan.energy())
print(plan.occupancy_margin())
```

`plan.t` and `plan.s` give time and progress at each breakpoint. The rows of `plan.velocity` correspond to intervals. The conflict-occupancy margin is measured in seconds. It does not measure Euclidean distance.

## Experiment map

| Paper | Saved records in results/ | Module under experiments/ |
|---|---|---|
| Table III and Figs. 3–4 | weight_sweep.csv | weight_sweep |
| Table IV | timing_norms.csv | timing_norms |
| Table V | ordering_comparison.csv | ordering_comparison |
| Section VI parameter study | pggo_sensitivity.csv and parameter_comparison.csv | pggo_sensitivity and verify_results |
| Figs. 5–6 | baselines_proposed.csv, baselines_milp.csv and baselines_convex.csv | baseline_comparison and plot_baselines |
| Table VI and Figs. 7–12 | tracking_summary.csv and tracking/*.npz | archive, verify_results and tracking |

## Optional new runs

These can be expensive. Generated files go to `output/`. Each invocation replaces the corresponding output CSV. The archived results remain unchanged.

```sh
python -m experiments.ordering_comparison -N 10 --cases 1
python -m experiments.pggo_sensitivity -N 10 --cases 1
python -m experiments.baseline_comparison proposed --paper
python -m experiments.baseline_comparison milp --paper
python -m experiments.baseline_comparison convex --paper
python -m experiments.tracking intersection -N 10 --paper-plan
python -m experiments.tracking roundabout -N 10 --paper-plan
```

The baseline option `--paper` selects all reported weights for each fleet size in a single invocation. Use `-N` and `--cases` for smaller subsets. The tracking option `--paper-plan` reruns the controller from a saved plan. Omitting it plans the same scenario again; the results can then differ from Table VI in the last digits.
