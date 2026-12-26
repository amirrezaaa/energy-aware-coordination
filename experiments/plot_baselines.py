"""Figs. 5 and 6 from the CSV files of baseline_comparison.py."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .common import RESULTS

COLOURS = {"proposed": "tab:blue", "convex": "tab:green", "milp": "tab:orange"}
MARKERS = {0.0: "o", 0.3: "v", 0.5: "s", 0.7: "D", 1.0: "^"}


def load(folder):
    df = pd.concat([pd.read_csv(f) for f in sorted(folder.glob("baselines_*.csv"))])
    df = df.dropna(subset=["T", "E"])
    # At lambda = 0 nothing limits the travel time of the relaxed SOCP (it exceeds 1700 s).
    return df[~((df.method == "convex") & (df["lambda"] == 0))].copy()


def lines(ax, df, column, scale=1.0):
    for (method, lam), group in df.groupby(["method", "lambda"], dropna=False):
        mean = group.groupby("N")[column].mean() / scale
        name = {"proposed": "PGGO+LS", "convex": "Relaxed SOCP", "milp": "MILP"}[method]
        label = name if method == "milp" else rf"{name}, $\lambda={lam:g}$"
        if column == "runtime" and (method == "milp" or lam == 0.7):
            bounds = group.groupby("N")[column].agg(["min", "max"]) / scale
            ax.fill_between(bounds.index, bounds["min"], bounds["max"], alpha=.14, color=COLOURS[method])
        ax.plot(mean.index, mean, color=COLOURS[method], marker=MARKERS.get(lam, "P"), ms=4, lw=1,
                alpha=1 if method == "milp" else 0.4 + 0.6 * lam, label=label)
    ax.set_xlabel("number of vehicles")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS, help="use 'results' for the data of the paper")
    args = parser.parse_args()
    df = load(args.folder)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, column, scale, label in zip(axes, ("T", "E", "runtime"), (1, 1000, 1),
                                        ("transport time [s]", "energy surrogate [kJ]", "computation time [s]")):
        lines(ax, df, column, scale)
        ax.set_ylabel(label)
    axes[1].set_yscale("log")
    axes[2].set_yscale("log")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / "baselines.pdf")

    # Stretch every plan of a scenario to the longest duration, which scales E by (T / Tc)^2.
    longest = df.groupby(["N", "case"])["T"].transform("max")
    df["E_common"] = df["E"] * (df["T"] / longest) ** 2
    fig, ax = plt.subplots(figsize=(6, 5.2))
    lines(ax, df, "E_common", 1000)
    ax.set(ylabel="energy at common duration [kJ]", yscale="log")
    ax.legend(fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout()
    fig.savefig(RESULTS / "equal_time_energy.pdf")

    print(df.groupby(["method", "lambda", "N"], dropna=False)[["T", "E", "E_common", "runtime"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
