"""Sweeps asked for by Prof. Tripathi (Dec 2026): vary the number of drones, the size of the
search area, the shape of the search area, and the density of people to rescue.

Each point runs four trajectory + communication combinations (lawnmower or ours, periodic or
ours) on the same 10 maps, and saves every mission to results_sweeps.jsonl.

Run:
    python3 run_sweeps.py               # run every sweep (resumes if stopped), then plot
    python3 run_sweeps.py swarm_size    # run one sweep, then plot
    python3 run_sweeps.py plot          # plot only, from results_sweeps.jsonl
"""
import json
import os
import sys
from multiprocessing import Pool

from common import default_settings
from sim import run_mission

out_file = "results_sweeps.jsonl"
seeds = range(10)
t_mission = 2500
base_grid = 40
base_people = 15
base_t_cover = 200

combos = [("lawnmower", "periodic"), ("lawnmower", "distributed"),
          ("ours", "periodic"), ("ours", "distributed")]


# ---------------------------------------------------------------- sweep points

def swarm_size_points():
    # vary the number of drones on the 400 m x 400 m map; Cover at 100 s so large swarms
    # are still below 100%
    return [dict(label=str(n), x=n, settings=dict(n_drones=n, T_cover=100))
            for n in (2, 4, 6, 8, 10, 12)]


def area_size_points():
    # vary the side of a square map, keeping the same density of people;
    # Cover is taken at a time that grows with the area (200 s at 400 m)
    points = []
    for side in (300, 400, 500, 600):
        grid = side // 10
        scale = (grid / base_grid) ** 2
        points.append(dict(label=f"{side} m", x=side,
                           settings=dict(grid=grid, n_humans=round(base_people * scale),
                                         ground_station=(side / 2, 0.0),
                                         T_cover=round(base_t_cover * scale))))
    return points


def area_shape_points():
    # keep the area near 160,000 m^2 and change the shape; drones launch from the bottom edge
    shapes = [("square 400 x 400", 40, 40), ("wide 570 x 280", 57, 28),
              ("wide 800 x 200", 80, 20), ("tall 200 x 800", 20, 80)]
    return [dict(label=name, x=k, settings=dict(grid=gx, grid_y=gy, ground_station=(gx * 5.0, 0.0)))
            for k, (name, gx, gy) in enumerate(shapes)]


def density_points():
    # vary the number of people on the 400 m x 400 m map
    return [dict(label=str(n), x=n, settings=dict(n_humans=n)) for n in (5, 15, 30, 60)]


sweeps = {
    "swarm_size": dict(points=swarm_size_points, x_label="number of drones"),
    "area_size": dict(points=area_size_points, x_label="side of the square area [m]"),
    "area_shape": dict(points=area_shape_points, x_label="area shape (same area)"),
    "density": dict(points=density_points, x_label="people in the 400 m x 400 m area"),
}


# ---------------------------------------------------------------- running

def job_key(sweep, label, planner, policy, seed):
    # build one unique name per run, used to skip runs already in the results file
    return f"{sweep}|{label}|{planner}|{policy}|{seed}"


def run_one(job):
    # run one mission for one sweep point, combination and map
    sweep, point, planner, policy, seed = job
    S = dict(default_settings, T=t_mission, stop_when_done=True, planner=planner, policy=policy, seed=seed)
    S.update(point["settings"])
    result = run_mission(S)
    result.update(sweep=sweep, label=point["label"], x=point["x"], T_cover=S["T_cover"],
                  key=job_key(sweep, point["label"], planner, policy, seed))
    return result


def load_results():
    # read every finished run from the results file
    if not os.path.exists(out_file):
        return []
    with open(out_file) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def list_jobs(sweep_names):
    # list every run still to do, slow points first so both cores stay busy to the end
    done = {r["key"] for r in load_results()}
    jobs = []
    for sweep in sweep_names:
        for point in sweeps[sweep]["points"]():
            for planner, policy in combos:
                for seed in seeds:
                    if job_key(sweep, point["label"], planner, policy, seed) not in done:
                        jobs.append((sweep, point, planner, policy, seed))
    jobs.sort(key=lambda j: -j[1]["settings"].get("n_drones", 4) * j[1]["settings"].get("grid", base_grid))
    return jobs


def run_jobs(jobs):
    # run the jobs on 2 cores and save each result as soon as it finishes
    print(f"{len(jobs)} runs to do", flush=True)
    with Pool(2) as pool, open(out_file, "a") as fh:
        for k, result in enumerate(pool.imap_unordered(run_one, jobs)):
            fh.write(json.dumps(result, default=float) + "\n")
            fh.flush()
            if k % 20 == 0:
                print(f"  {k + 1}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    names = [a for a in args if a in sweeps] or list(sweeps)
    if "plot" not in args:
        run_jobs(list_jobs(names))
    import report_sweeps
    report_sweeps.make_all(load_results())
