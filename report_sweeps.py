"""Figures (varying_*.png and summary_*.png) for run_sweeps.py."""
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_sweeps import sweeps, combos

combo_label = {("lawnmower", "periodic"): "lawnmower + periodic (both baseline)",
         ("lawnmower", "distributed"): "lawnmower + our comm",
         ("ours", "periodic"): "our trajectory + periodic",
         ("ours", "distributed"): "our trajectory + our comm (both ours)"}
combo_color = {("lawnmower", "periodic"): "#9aa0a6", ("lawnmower", "distributed"): "#7fb7a0",
         ("ours", "periodic"): "#e07a5f", ("ours", "distributed"): "#3d9970"}

# metric name in the results, title on the plot, scale
metrics = [("cover_T", "Cover(T) [%]", 100),
           ("T_r", "rescue time T_r [s]", 1),
           ("t_people90", "time until 90% of people verified [s]", 1)]

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------- numbers

def mean_se(values):
    # get the mean and standard error, skipping missing values (NaN)
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return math.nan, math.nan
    return v.mean(), (v.std(ddof=1) / math.sqrt(v.size) if v.size > 1 else 0.0)


def group_runs(results, sweep):
    # group the runs of one sweep by point label and combination, sorted by map seed
    points = sweeps[sweep]["points"]()
    groups = {}
    for p in points:
        for combo in combos:
            runs = [r for r in results if r["sweep"] == sweep and r["label"] == p["label"]
                    and (r["planner"], r["policy"]) == combo]
            groups[(p["label"], combo)] = sorted(runs, key=lambda r: r["seed"])
    return points, groups


# ---------------------------------------------------------------- figures

# file name of each metric's summary figure
file_name = {"cover_T": "cover", "T_r": "rescue_time", "t_people90": "people_verified"}
# panel title of each sweep in a summary figure
panel_title = {"swarm_size": "(a) number of drones", "area_size": "(b) size of the search area",
               "area_shape": "(c) shape of the search area", "density": "(d) density of people"}


def log_time_axis(ax):
    # show a time axis on a log scale so 2 drones and 12 drones both stay readable
    ax.set_yscale("log")
    ax.set_yticks([100, 200, 300, 500, 700], ["100", "200", "300", "500", "700"])
    ax.minorticks_off()


def draw_metric(ax, results, sweep, key, scale):
    # draw one metric against one sweep variable, one line per combination
    points, groups = group_runs(results, sweep)
    xs = [k if sweep == "area_shape" else p["x"] for k, p in enumerate(points)]
    for combo in combos:
        stats = [mean_se([r[key] * scale for r in groups[(p["label"], combo)]]) for p in points]
        means = [m for m, _ in stats]
        errs = [e for _, e in stats]
        ax.errorbar(xs, means, yerr=errs, color=combo_color[combo], label=combo_label[combo], marker="o", ms=4,
                    capsize=2, lw=1.6, ls="--" if combo[1] == "periodic" else "-")
    ax.set_xticks(xs, [p["label"] for p in points], fontsize=8)
    ax.set_xlabel(sweeps[sweep]["x_label"], fontsize=8)
    if sweep == "swarm_size" and key in ("T_r", "t_people90"):
        log_time_axis(ax)


def add_legend(fig, ax, bottom=0.07):
    # put one shared legend under the panels
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, bottom, 1, 1))


def plot_sweep(results, sweep):
    # plot one sweep variable: three panels, one per metric
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (key, title, scale) in zip(axs, metrics):
        draw_metric(ax, results, sweep, key, scale)
        ax.set_title(title, fontsize=9)
    if sweep == "swarm_size":
        axs[0].set_title("Cover(100 s) [%]", fontsize=9)
    add_legend(fig, axs[0], bottom=0.14)
    fig.savefig(f"varying_{sweep}.png", dpi=200)
    plt.close(fig)


def plot_summary(results, key, title, scale):
    # plot one metric: four panels, one per sweep variable
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.9))
    for ax, sweep in zip(axs.ravel(), sweeps):
        draw_metric(ax, results, sweep, key, scale)
        ax.set_title(panel_title[sweep], fontsize=9)
    fig.suptitle(title, fontsize=10)
    add_legend(fig, axs[0, 0])
    fig.savefig(f"summary_{file_name[key]}.png", dpi=200)
    plt.close(fig)


def make_all(results):
    # draw one figure per sweep variable, and one summary figure per metric
    done = [sweep for sweep in sweeps if any(r["sweep"] == sweep for r in results)]
    for sweep in done:
        plot_sweep(results, sweep)
    if len(done) == len(sweeps):
        for key, title, scale in metrics:
            plot_summary(results, key, title, scale)
    print(f"{len(results)} runs: wrote varying_*.png and summary_*.png")
