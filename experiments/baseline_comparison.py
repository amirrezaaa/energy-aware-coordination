"""Figs. 5 and 6: proposed planner, MILP baseline and convex baseline on the evaluation scenarios.

The MILP is stopped after 600 s per scenario, so N >= 25 takes a while. The convex baseline
needs a MOSEK licence and was only used up to N = 25.
"""
import argparse
import time
from functools import partial

from coordination.local_search import local_search
from coordination.ordering import pggo
from coordination.scenarios import evaluation_scenario

from .common import RESULTS, add_arguments, run, selected_cases


def proposed(scenario, lam):
    start = time.perf_counter()
    order, _ = pggo(scenario, lam)
    order, plan = local_search(scenario, order, lam)
    runtime = time.perf_counter() - start
    if plan.occupancy_margin() < -1e-6:
        raise RuntimeError("conflict region occupied by two vehicles")
    return {"T": plan.transport_time(), "E": plan.energy(), "runtime": runtime, "status": "ok", "order": order}


def milp(scenario):
    from baselines.milp import solve
    try:
        res = solve(scenario)
    except RuntimeError as error:
        return {"T": None, "E": None, "runtime": None, "status": str(error), "order": None}
    status = "optimal" if res["optimal"] else f"gap {res['gap']}"
    return {"T": res["T"], "E": res["E"], "runtime": res["solve_time"], "status": status, "order": None}


def convex(scenario, lam, solver):
    import cvxpy as cp
    from baselines.convex import solve
    try:
        res = solve(scenario, lam, solver)
    except (cp.SolverError, ValueError) as error:
        return {"T": None, "E": None, "runtime": None, "status": str(error), "order": None,
                "order_source": None, "physical_overlaps": None}
    ok = res["order_source"] == "SOCP"
    return {"T": res["T"] if ok else None, "E": res["E"] if ok else None, "runtime": res["runtime"],
            "status": "optimal" if ok else "excluded fallback", "order": res["order"],
            "order_source": res["order_source"], "physical_overlaps": res["physical_overlaps"]}


def evaluate(job, method, solver):
    n, case, lam = job
    scenario = evaluation_scenario(n, case)
    if method == "proposed":
        res = proposed(scenario, lam)
    elif method == "milp":
        res = milp(scenario)
    else:
        res = convex(scenario, lam, solver)
    J = None if res["T"] is None or lam is None else scenario.objective(res["T"], res["E"], lam)
    return [{"N": n, "case": case, "method": method, "lambda": lam, "J": J, **res}]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=["proposed", "milp", "convex"])
    parser.add_argument("--lam", type=float, nargs="+", default=[0.0, 0.7, 1.0])
    parser.add_argument("--solver", default="MOSEK", help="conic solver for the convex baseline")
    parser.add_argument("--paper", action="store_true", help="use the paper's fleet-dependent weights and SOCP range")
    add_arguments(parser)
    args = parser.parse_args()
    if args.method == "convex" and args.paper:
        args.N = [n for n in args.N if n <= 25]
    weights = [None] if args.method == "milp" else args.lam
    jobs = [(n, case, lam) for n, case in selected_cases(args) for lam in weights]
    if args.paper and args.method != "milp":
        jobs = [(n, case, lam) for n, case in selected_cases(args)
                for lam in ([0., .3, .5, .7, 1.] if n <= 25 else [0., .7, 1.])]
    if not jobs:
        parser.error("no matching scenarios")
    run(partial(evaluate, method=args.method, solver=args.solver), jobs,
        RESULTS / f"baselines_{args.method}.csv", args.workers)


if __name__ == "__main__":
    main()
