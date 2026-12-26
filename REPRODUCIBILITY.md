# Experiment records and scope

## Scenarios and units

The 70 evaluation cases use seed 88888, with ten cases at each fleet size from 10 to 40 in steps of five. In `data/evaluation_cases.csv`, vehicle and path indices start at zero. Cases start at one. Position 2 denotes a follower initially 18 m upstream of the first vehicle. The additional setback applies to both vehicles sharing a path. See `coordination/scenarios.py` for the path construction and `coordination/parameters.py` for the vehicle and PGGO parameters.

CSV times are seconds and energies are joules unless the field name states otherwise. The ordering and proposed-baseline records report arrival on the 0.1 s grid with a 1 mm end tolerance. The path search, weight sweep, norm study and tracking reference use continuous segment durations. The field `continuous_time_s` preserves this distinction. The planner uses floating-point tolerances, including incoming velocity keys rounded to six decimal places. The mathematical exactness statement concerns the ideal reduced graph. Near ties can change later insertions and local search.

## Which records enter the paper

- Table III uses 101 common orders at each of 11 weights. Table IV contains 21 comparisons regenerated with the supplied timing module. The reported means agree at the displayed precision.
- Table V averages 100 successful random permutations within each case before averaging cases. Failed random trials are replaced. WCG is available for nine cases at N = 35. First-improvement local search uses one start and at most 14 iterations.
- The perturbation archive has 1,400 rows. Excluding unshifted case 1 at N = 20 and 40 leaves 1,360 rows. The reported 3.4% is the arithmetic mean of the 68 scenario-wise relative changes from Table II to the parameter search output. The parameter search itself is not rerun by the verifier.
- The sensitivity and ordering experiments are separate runs. For N = 35, case 2, the nominal PGGO order agrees but the sensitivity run gives 106.3 s and the ordering run gives 109.1 s. The cause is unresolved. The scripts use the nominal reference within each study. Do not mix individual observations across these runs.
- The proposed comparison file follows the experiment records used for the manuscript. The source column marks all 70 weight-0.7 records from Table V as `ordering`, all 20 weight-1 cases at N = 20 and 25 from a separate validated rerun as `recomputed`, and the other 200 as `sweep`. Every record includes its final insertion order. Occupancy counts come from the original validation logs. The fast check reads these counts without replanning all 290 cases.
- MILP includes 64 validated profiles. Four conflict-occupancy failures and two unreachable segments are excluded. The runtime covers the upper-level solve. HiGHS may return different schedules with the same makespan and different energy. The 600 s limit applies to the solver.
- The SOCP archive includes 172 optimal relaxations and 28 excluded fallback outcomes. Every optimal relaxation had at least one precedence violation after physical time reconstruction. The column `physical_overlaps` counts these violations. The upper stage used a free-flow order in 27 excluded cases. The original experiments also used a fallback event scheduler. The release marks unsuccessful solves as excluded and does not recreate those discarded schedules. Relaxed results are benchmarks only.
- Figures 5 and 6 omit the SOCP at weight 0. Compute the common duration separately for each scenario as the largest reported T among included methods and weights. Retiming multiplies E by (T / Tc)^2. The comparison of weights 0.7 and 1 uses paired percentage changes. Runtime ranges are sample minima and maxima. Jobs sometimes ran concurrently, so wall times depend on the machine and load.

## Closed-loop records

The six files under `results/tracking/` contain the paths, path IDs, masses, drag coefficients, insertion order, progress nodes, time stamps, reference states, simulated states, controls and arrival times. For N = 40 at the intersection, the second vehicles on paths 2 and 3 leave along horizontal exits (`straight_exits` in `nominal_scenario`). Table IV and the 70 evaluation cases use the default exits. State order in the arrays is x, y, heading, speed, steering. Equations (25) and (27) list speed before heading, so the two corresponding entries in the weight matrices are exchanged. Inputs are acceleration and steering rate.

The discrete simulation starts from rest. Arrival requires distance to the endpoint at most 0.6 m and speed magnitude at most 0.15 m/s. Position errors use each vehicle's active samples through arrival. The minimum center distance uses linear interpolation over intervals when both vehicles are active. The stored trajectory checks do not establish robustness to disturbances.

The checks were run with Python 3.11.14, NumPy 2.4.6, SciPy 1.16.3, pandas 3.0.0 and Matplotlib 3.10.8. The archive documents the study results. New solver runs and newly generated reference plans may differ.
