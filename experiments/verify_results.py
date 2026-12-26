"""Recalculate the manuscript summaries from the archived experiments without optimization."""
import json

import numpy as np
import pandas as pd

from .archive import DATA, check_tracking

KEY = ["N", "case"]


def read(name):
    return pd.read_csv(DATA / (name + ".csv"))


def require(condition, label):
    if not condition:
        raise ValueError(f"Archive check failed for {label}")


def held_out(df):
    return df.loc[~(df.N.isin([20, 40]) & (df.case == 1))].copy()


def verify():
    w = read("weight_sweep")
    require(len(w) == 1111 and w.groupby("lambda").order.nunique().eq(101).all(), "weight sweep")
    means = w.groupby("lambda")[["T", "E"]].mean()
    means["E"] /= 1000
    print("Table III (seconds, kJ)\n", means.round(4))
    np.testing.assert_allclose(means.loc[.7].values, [81.44, 48.730], atol=.005)
    norm = read("timing_norms")
    d = norm.groupby("lambda")[["dT", "dE", "dJ"]].mean().round(1)
    require(len(norm) == 21, "timing cases")
    np.testing.assert_allclose(d, [[62.8, -54.4, -54.4], [81.4, -60.5, 67.5], [81.5, -61.8, 81.5]])
    print("Table IV (%)\n", d)
    o = read("ordering_comparison")
    p, m, c = (read("baselines_" + k) for k in ("proposed", "milp", "convex"))
    for df in (o, p, c.dropna(subset=["T"])):
        require(all(sorted(json.loads(row.order)) == list(range(row.N)) for row in df.itertuples()), "permutations")
    require(o.groupby("method").size().to_dict() == {"PGGO": 70, "PGGO+LS": 70, "Random": 7000,
                                                   "Random+LS": 70, "WCG": 69}, "method counts")
    require(o[o.method == "Random"].groupby(KEY).size().eq(100).all(), "random replicates")
    g = o.groupby(KEY + ["method"])[["T", "E", "J", "runtime"]].mean()
    j = g.J.unstack()
    wins = [(j.PGGO < j.Random).sum(), (j["PGGO+LS"] < j["Random+LS"]).sum()]
    require(wins == [63, 62], "ordering wins")
    print("Table V (seconds, kJ, dimensionless J, seconds)\n",
          g.assign(E=g.E / 1000).groupby(["method", "N"]).mean().round(3).to_string())
    print("PGGO vs random mean and PGGO+LS vs Random+LS", *wins)
    s = held_out(read("pggo_sensitivity")).join(j.Random, on=KEY)
    require(len(s) == 1360 and s.groupby(KEY).size().eq(20).all() and s.order_changed.sum() == 554
            and (s.J < s.Random).sum() == 1220 and round(s.dJ.abs().mean(), 2) == 1.19, "sensitivity")
    w0 = held_out(read("parameter_comparison"))
    require(len(w0) == 68 and round(w0.dJ_pct.mean(), 1) == 3.4, "search weights")
    print("Sensitivity on 68 scenarios (% mean absolute change, number of order changes)\n",
          s.assign(change=s.dJ.abs()).groupby("parameter").agg({"change": "mean", "order_changed": "sum"}))
    print("Search vs Table II, mean of scenario-wise percentage changes", w0.dJ_pct.mean())
    require(len(p) == 290 and p.occupancy_violations.eq(0).all() and not p.duplicated(KEY + ["lambda"]).any(),
            "archived occupancy flags and unique scenario weights")
    np.testing.assert_allclose(p.J, p["lambda"] * p["T"] / p.T0 + (1 - p["lambda"]) * p.E / p.E0)
    require(len(m) == 70 and len(c) == 200, "baseline counts")
    m = m.dropna(subset=["T", "E"]).set_index(KEY)
    c = c.dropna(subset=["T", "E"])
    require(len(m) == 64 and len(c) == 172 and c.physical_overlaps.gt(0).all(), "baseline inclusion")
    a, b = [p[p["lambda"] == l].set_index(KEY).sort_index() for l in (.7, 1)]
    np.testing.assert_allclose(a[["T", "E", "J", "runtime"]],
                               o[o.method == "PGGO+LS"].set_index(KEY).sort_index()[["T", "E", "J", "runtime"]])
    saving = 100 * (1 - a.E / b.E).mean()
    increase = 100 * (a["T"] / b["T"] - 1).mean()
    require(round(saving, 1) == 21.0 and round(increase, 1) == 4.7, "scenario-wise changes")
    def lower(other):
        # The same positive common duration squared cancels on both sides.
        ours = a.loc[other.index]
        return int((ours.E * ours["T"]**2 < other.E * other["T"]**2).sum())
    require((lower(b), lower(m)) == (52, 63), "equal-time comparison")
    times = a.loc[40].runtime
    np.testing.assert_allclose([times.mean(), times.std(), times.median(), times.max()],
                               [166.29, 76.18, 153.79, 307.21], atol=.005)
    print(f"Section VI-D, energy reduction {saving:.1f}%, time increase {increase:.1f}%")
    print(f"After retiming, {lower(b)}/70 vs weight 1 and {lower(m)}/64 vs MILP")
    print("Table VI (layout, N, RMSE, max error, time difference, energy change %, minimum distance)")
    summary = read("tracking_summary")
    require(set(zip(summary.topology, summary.N)) ==
            {(layout, n) for layout in ("intersection", "roundabout") for n in (10, 25, 40)}, "six tracking records")
    for row in summary.itertuples():
        x = check_tracking(row.topology, row.N)
        values = [x[k] for k in ("position_rmse", "position_max", "time_difference",
                                 "energy_difference_pct", "min_distance")]
        np.testing.assert_allclose(values, [row.position_rmse_m, row.position_max_m, row.time_difference_s,
                                            row.energy_difference_pct, row.min_center_distance_m], atol=1e-7)
        print(row.topology, row.N, "%.3f %.3f %.3f %.2f %.3f" % tuple(values))
    print("Archived result checks passed.")


if __name__ == "__main__":
    verify()
