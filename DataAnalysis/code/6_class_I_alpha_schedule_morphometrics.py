"""Compare class I experiment, fixed-alpha ARFIMA, and scheduled-alpha ARFIMA.

Run from any directory. Paths and plotting settings are editable below.
The first two groups reuse the caches of 6_simulation_morphometrics.py.
Scheduled SWCs use exactly the same graph metrics as that analysis.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys

REPO_DIR = Path(__file__).resolve().parents[2]
for source in (REPO_DIR / "DataAnalysis/src", REPO_DIR / "DendroTree/src"):
    sys.path.insert(0, str(source))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dendrogenesis import project_style
from dendrotree.nx_graph import nx_graph, metrics
from dendrotree.tree_structure import swc_rx


# EDIT INPUTS AND PLOTTING SETTINGS HERE.
RESULT_DIR = REPO_DIR / "DataAnalysis/Result/6_simulation_morphometrics"
REAL_CACHE = RESULT_DIR / "raw_data/save_compute_REAL.json"
FIXED_ALPHA_CACHE = RESULT_DIR / "raw_data/ARFIMA_zero_drift/save_compute.json"
SCHEDULED_BASE = REPO_DIR / "SimulationTree/simulation_result_alpha_schedule"
# None selects the only run folder. If several exist, specify one explicitly.
SCHEDULED_RUN_DIR = None  # e.g. SCHEDULED_BASE / "class_I_alpha_schedule_ae4adef22c96"
REAL_START_HOUR_AEL = 16.0
REAL_FRAME_INTERVAL_MIN = 1.0
FIXED_START_HOUR_AEL = 16.0
FIXED_FRAME_INTERVAL_MIN = 1.0
PLOT_START_HOUR_AEL = 16.0
PLOT_END_HOUR_AEL = 21.0
MAX_WORKERS = 4
FORCE_RECOMPUTE = False
OUTPUT_NAME = "special_4col_class_I_experiment_fixed_alpha_scheduled_alpha"

METRIC_LABELS = {
    "total_length": r"Total length ($\mu$m)",
    "semi-minor_axis": r"Semi-minor axis ($\mu$m)",
    "number_of_branches": "Branching points #",
    "density": r"Density ($\mu$m$^{-1}$)",
}
GROUPS = [("experiment", "Experiment", "black"),
          ("fixed_alpha", "Fixed α", "tab:red"),
          ("scheduled_alpha", "Scheduled α", "tab:blue")]
CACHE_VERSION = 1


def select_scheduled_run():
    if SCHEDULED_RUN_DIR is not None:
        selected = Path(SCHEDULED_RUN_DIR)
        if not selected.is_dir():
            raise FileNotFoundError(selected)
        return selected
    candidates = sorted(p for p in SCHEDULED_BASE.glob("*")
                        if p.is_dir() and any(p.glob("*/*/launcher_config.json")))
    if len(candidates) != 1:
        raise ValueError(f"Set SCHEDULED_RUN_DIR explicitly; found {len(candidates)} runs: "
                         + ", ".join(p.name for p in candidates))
    return candidates[0]


def load_cached_group(path, block, group, start_hour, frame_interval):
    data = json.loads(path.read_text())["class_I"][block]
    rows = []
    for observation, records in data.items():
        for record in records:
            hour = start_hour + float(record["time"]) * frame_interval / 60.0
            if PLOT_START_HOUR_AEL <= hour <= PLOT_END_HOUR_AEL:
                rows.append(dict(group=group, observation=observation, hour_ael=round(hour, 8),
                                 **{metric: record[metric] for metric in METRIC_LABELS}))
    if not rows:
        raise ValueError(f"No class I {group} data in plotting interval: {path}")
    return rows


def scheduled_job(folder, cache_dir):
    config_path = folder / "launcher_config.json"
    config = json.loads(config_path.read_text())
    params_path = folder / "params.json"
    params = json.loads(params_path.read_text())
    start = float(config["start_hours_ael"][0])
    dt = float(params["dt"])
    if not np.isclose(dt, config["dt"]) or not np.isclose(params["max_t"], config["max_t"]):
        raise ValueError(f"Launcher and simulation timing disagree: {folder}")
    if not np.array_equal(params["schedule_arfima_alpha"], config["schedule_arfima_alpha"]):
        raise ValueError(f"Launcher and simulation alpha schedules disagree: {folder}")
    paths = sorted((folder / "swc").glob("*.swc"), key=lambda p: int(p.stem))
    final_step = int(round(float(params["max_t"]) / dt))
    if not paths or int(paths[-1].stem) != final_step:
        raise ValueError(f"Completed simulation is missing its final SWC: {folder}")
    signature = dict(version=CACHE_VERSION, folder=str(folder.resolve()),
                     config=config, params=params,
                     files=[(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths])
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    return dict(paths=[str(p) for p in paths], start=start, dt=dt,
                observation=f"{folder.parent.name}/{folder.name}",
                cache=str(cache_dir / f"{digest}.json")), config


def compute_scheduled_metrics(job):
    cache = Path(job["cache"])
    if cache.exists() and not FORCE_RECOMPUTE:
        return json.loads(cache.read_text())
    rows = []
    for filename in job["paths"]:
        path = Path(filename)
        graph = nx_graph.rx2nx(swc_rx.swc2rx(path.read_text()))
        length = float(metrics.total_length(graph))
        ellipse = metrics.tree_inertia_and_equivalent_ellipse(graph)
        area = float(np.pi * ellipse["semi_minor"] * ellipse["semi_major"])
        rows.append(dict(group="scheduled_alpha", observation=job["observation"],
                         hour_ael=round(job["start"] + int(path.stem) * job["dt"] / 60.0, 8),
                         total_length=length, **{
                             "semi-minor_axis": float(ellipse["semi_minor"]),
                             "number_of_branches": int(metrics.n_branch_points(graph)),
                             "density": length / area if area > 0 else float("nan"),
                         }))
    temporary = cache.with_suffix(".tmp")
    temporary.write_text(json.dumps(rows))
    temporary.replace(cache)
    return rows


def summarize(frame):
    if frame.duplicated(["group", "observation", "hour_ael"]).any():
        raise ValueError("Duplicate observation/time rows would bias the averages.")
    long = frame.melt(id_vars=["group", "observation", "hour_ael"],
                      value_vars=list(METRIC_LABELS), var_name="metric", value_name="value")
    long["value"] = long["value"].replace([np.inf, -np.inf], np.nan)
    # ddof=0 matches the existing morphometrics figure. Each simulation is one observation.
    return (long.groupby(["group", "metric", "hour_ael"])["value"]
            .agg(mean="mean", std=lambda x: x.std(ddof=0), n="count").reset_index())


def plot_comparison(summary, counts, plot_dir):
    project_style.set_style()
    fig, axes = plt.subplots(1, 4, figsize=(project_style.mm_to_in(200), project_style.mm_to_in(57)))
    for ax, (metric, label) in zip(axes, METRIC_LABELS.items()):
        for group, group_label, color in GROUPS:
            values = summary[(summary.group == group) & (summary.metric == metric)].sort_values("hour_ael")
            hours, mean, std = (values[c].to_numpy(float) for c in ["hour_ael", "mean", "std"])
            ax.plot(hours, mean, color=color, label=f"{group_label} (n={counts[group]})")
            ax.fill_between(hours, mean - std, mean + std, color=color, alpha=0.15)
        ax.set_ylabel(label)
        ax.set_xlabel("Time (h) AEL")
        ax.set_xlim(PLOT_START_HOUR_AEL, PLOT_END_HOUR_AEL)
        ax.set_box_aspect(1)
    axes[-1].legend(frameon=False, fontsize=6)
    fig.suptitle("Class I: experiment, fixed α and scheduled α", fontsize=9)
    fig.tight_layout()
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(plot_dir / f"{OUTPUT_NAME}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    if PLOT_END_HOUR_AEL <= PLOT_START_HOUR_AEL:
        raise ValueError("Plot end must follow plot start.")
    run_dir = select_scheduled_run()
    plot_dir = RESULT_DIR / "plots"
    raw_dir = RESULT_DIR / "raw_data/class_I_alpha_comparison"
    cache_dir = raw_dir / "scheduled_cache"
    plot_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = load_cached_group(REAL_CACHE, "real", "experiment", REAL_START_HOUR_AEL, REAL_FRAME_INTERVAL_MIN)
    rows += load_cached_group(FIXED_ALPHA_CACHE, "simu", "fixed_alpha", FIXED_START_HOUR_AEL, FIXED_FRAME_INTERVAL_MIN)
    jobs, configurations = [], []
    for config_path in sorted(run_dir.glob("*/*/launcher_config.json")):
        folder = config_path.parent
        if not (folder / "completed.json").exists():
            print(f"Skipping unfinished simulation: {folder}", flush=True)
            continue
        job, config = scheduled_job(folder, cache_dir)
        jobs.append(job)
        configurations.append(config)
    if not jobs:
        raise ValueError(f"No completed scheduled simulations: {run_dir}")
    if any(c != configurations[0] for c in configurations[1:]):
        raise ValueError("Selected folder contains different simulation configurations; select a homogeneous batch.")
    config = configurations[0]
    print(f"Scheduled run: {run_dir.name}; alpha starts/values (AEL): "
          f"{list(zip(config['start_hours_ael'], config['alpha_values']))}", flush=True)
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(compute_scheduled_metrics, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            print(f"Scheduled metrics: {i}/{len(jobs)} runs", flush=True)
    frame = pd.DataFrame(rows)
    frame = frame[frame.hour_ael.between(PLOT_START_HOUR_AEL, PLOT_END_HOUR_AEL)]
    counts = frame.groupby("group").observation.nunique().to_dict()
    if any(counts.get(group, 0) == 0 for group, _, _ in GROUPS):
        raise ValueError("Each comparison group must have data within the plotting interval.")
    summary = summarize(frame)
    frame.to_csv(raw_dir / "metrics_per_observation.csv", index=False)
    summary.to_csv(raw_dir / "metrics_mean_std.csv", index=False)
    (raw_dir / "sources.json").write_text(json.dumps(dict(
        real_cache=str(REAL_CACHE), fixed_cache=str(FIXED_ALPHA_CACHE), scheduled_run=str(run_dir),
        real_start_hour_ael=REAL_START_HOUR_AEL, real_frame_interval_min=REAL_FRAME_INTERVAL_MIN,
        fixed_start_hour_ael=FIXED_START_HOUR_AEL, fixed_frame_interval_min=FIXED_FRAME_INTERVAL_MIN,
        scheduled_configuration=config, observation_counts=counts, std_ddof=0,
        aggregation="Each acquisition/simulation is one observation; repeats are not averaged first."
    ), indent=2) + "\n")
    plot_comparison(summary, counts, plot_dir)
    print(f"Included observations: {counts}")
    print(f"Saved: {plot_dir / (OUTPUT_NAME + '.png')}")


if __name__ == "__main__":
    main()
