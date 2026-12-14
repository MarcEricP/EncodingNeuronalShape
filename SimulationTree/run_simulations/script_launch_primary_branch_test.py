from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import tqdm


SIMULATION_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SIMULATION_DIR.parent
for source in (
    SIMULATION_DIR / "src",
    REPO_DIR / "DendroTree" / "src",
    REPO_DIR / "DataAnalysis" / "src",
):
    sys.path.insert(0, str(source))

from simulation_tree import run_simu

#MPLBACKEND=Agg
# Batch settings.
N_SIMULATIONS_PER_CLASS = 20
CLASS_I_RUN_HOURS = 40.0
CLASS_IV_RUN_HOURS = 20.0
DT_MIN = 1.0
BASE_SEED = 20261006
MAX_WORKERS = 5
RECOMPUTE = False
GENERATE_GRAPHICS = True

# Minimal initial morphologies. Class I keeps the length of init_state_primary.
CLASS_I_PRIMARY_COUNT = 1
CLASS_I_PRIMARY_LENGTH_UM = 30.0
PROTECT_CLASS_I_INITIAL_TREE = True
CLASS_IV_PRIMARY_COUNT = 4
CLASS_IV_PRIMARY_LENGTH_UM = 7.0
INITIAL_BRANCH_WIDTH_UM = 0.5

# Hold lambda and sigma at the first value of their original schedules.
LAMBDA_PER_UM_PER_MIN = 0.036
SIGMA_STD_UM = {
    "class_I": 0.725734,
    "class_IV": 0.888271,
}

OUTPUT_DIR = SIMULATION_DIR / "simulation_result_primary_branches" / "ARFIMA_zero_drift"
PLOT_DIR = OUTPUT_DIR / "plots"
REAL_METRICS_CACHE = (
    REPO_DIR
    / "DataAnalysis"
    / "Result"
    / "6_simulation_morphometrics"
    / "raw_data"
    / "save_compute_REAL.json"
)
REALISTIC_GEOMETRY_METRICS_CACHE = (
    REPO_DIR
    / "DataAnalysis"
    / "Result"
    / "6_simulation_morphometrics"
    / "raw_data"
    / "ARFIMA_zero_drift"
    / "save_compute.json"
)
EXPERIMENT_START_HOUR_AEL = 16.0
EXPERIMENT_COMPARISON_MIN = 300
EXPERIMENT_END_HOUR_AEL = (
    EXPERIMENT_START_HOUR_AEL + EXPERIMENT_COMPARISON_MIN / 60.0
)
METRICS = ("total_length", "semi-minor_axis", "number_of_branches", "density")
METRIC_LABELS = {
    "total_length": r"Total length (µm)",
    "semi-minor_axis": r"Semi-minor axis (µm)",
    "number_of_branches": "Branching points #",
    "density": r"Density (µm$^{-1}$)",
}


def build_primary_swc(n_branches: int, branch_length: float, width: float) -> str:
    """Return a root with equally spaced, unbranched primary neurites."""
    if n_branches < 1:
        raise ValueError("n_branches must be positive")
    if branch_length <= 0 or width <= 0:
        raise ValueError("branch_length and width must be positive")

    radius = width / 2.0
    rows = [f"1 1 0.000000 0.000000 0.000000 {radius:.6f} -1"]
    # A single class-I primary points left, matching init_state_primary.
    offset = np.pi if n_branches == 1 else 0.0
    for branch_index in range(n_branches):
        angle = offset + 2.0 * np.pi * branch_index / n_branches
        x = branch_length * np.cos(angle)
        y = branch_length * np.sin(angle)
        rows.append(
            f"{branch_index + 2} 3 {x:.6f} {y:.6f} 0.000000 "
            f"{radius:.6f} 1"
        )
    return "\n".join(rows) + "\n"


def build_schedules(n_class: str, max_t: float) -> dict:
    """Zero-drift ARFIMA parameters with constant lambda and sigma."""
    schedule_branching_lambda = (
        (0.0, max_t),
        (LAMBDA_PER_UM_PER_MIN, LAMBDA_PER_UM_PER_MIN),
    )
    schedule_arfima_kappa = ((0.0, max_t), (1.0, 1.0))
    schedule_arfima_loc = ((0.0, max_t), (0.0, 0.0))

    if n_class == "class_I":
        # alpha = 2*d + 1 = 0.46
        arfima_d = -0.27
        contact_memory = 3.0
        contact_retraction = -1.1
    elif n_class == "class_IV":
        # alpha = 2*d + 1 = 0.99522, approximately diffusive.
        arfima_d = -0.00239
        contact_memory = 5.0
        contact_retraction = -1.7
    else:
        raise ValueError(f"Unsupported class: {n_class}")

    # scipy.stats.laplace scale b has standard deviation sqrt(2)*b.
    laplace_scale = SIGMA_STD_UM[n_class] / np.sqrt(2.0)
    schedule_arfima_scale = ((0.0, max_t), (laplace_scale, laplace_scale))
    return {
        "schedule_branching_lambda": schedule_branching_lambda,
        "branching_age_dependance": None,
        "schedule_contact_memory_time": ((0.0, max_t), (contact_memory, contact_memory)),
        "schedule_contact_mean_retraction": ((0.0, max_t), (contact_retraction, contact_retraction)),
        "schedule_contact_std_retraction": ((0.0, max_t), (0.0, 0.0)),
        "arfima_d": arfima_d,
        "schedule_arfima_kappa": schedule_arfima_kappa,
        "schedule_arfima_loc": schedule_arfima_loc,
        "schedule_arfima_scale": schedule_arfima_scale,
    }


def stable_seed(n_class: str, repeat: int) -> int:
    key = f"{BASE_SEED}:{n_class}:{repeat}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def build_tasks(
    recompute: bool,
    generate_graphics: bool,
    class_i_max_t_min: float,
    class_iv_max_t_min: float,
) -> list[dict]:
    class_settings = {
        "class_I": (
            CLASS_I_PRIMARY_COUNT,
            CLASS_I_PRIMARY_LENGTH_UM,
            class_i_max_t_min,
        ),
        "class_IV": (
            CLASS_IV_PRIMARY_COUNT,
            CLASS_IV_PRIMARY_LENGTH_UM,
            class_iv_max_t_min,
        ),
    }
    tasks = []
    for n_class, (count, length, max_t_min) in class_settings.items():
        start_name = f"{count}_primary_{length:g}um"
        swc_text = build_primary_swc(count, length, INITIAL_BRANCH_WIDTH_UM)
        for repeat in range(N_SIMULATIONS_PER_CLASS):
            run_dir = OUTPUT_DIR / n_class / start_name / str(repeat)
            tasks.append(
                {
                    "n_class": n_class,
                    "repeat": repeat,
                    "start_name": start_name,
                    "swc_text": swc_text,
                    "run_dir": str(run_dir),
                    "seed": stable_seed(n_class, repeat),
                    "max_t_min": max_t_min,
                    "protect_initial_tree": (
                        PROTECT_CLASS_I_INITIAL_TREE if n_class == "class_I" else False
                    ),
                    "recompute": recompute,
                    "generate_graphics": generate_graphics,
                }
            )
    return tasks


def remove_swc_frames_after(swc_dir: Path, final_step: int) -> None:
    """Remove stale numeric SWCs beyond this run's requested endpoint."""
    if not swc_dir.is_dir():
        return
    for path in swc_dir.glob("*.swc"):
        try:
            step = int(path.stem)
        except ValueError:
            continue
        if step > final_step:
            path.unlink()


def generate_run_graphics(swc_dir: Path, final_step: int, recompute: bool) -> None:
    """Generate the standard SWC-sequence movie for one completed run."""
    from simulation_tree import graphics

    movie_path = swc_dir.parent / f"{swc_dir.name}_swc_sequence.mp4"
    if movie_path.exists() and not recompute:
        return
    folder_map = graphics.collect_swc_folders([str(swc_dir)])
    paths = [
        path
        for path in folder_map.get(str(swc_dir), [])
        if int(Path(path).stem) <= final_step
    ]
    if not paths:
        raise ValueError(f"No SWCs available for graphics generation: {swc_dir}")
    graphics.make_movie_for_folder(str(swc_dir), paths)


def run_one(task: dict) -> tuple[str, int, str]:
    run_dir = Path(task["run_dir"])
    swc_dir = run_dir / "swc"
    max_t_min = float(task["max_t_min"])
    final_step = int(round(max_t_min / DT_MIN))
    final_swc = swc_dir / f"{final_step}.swc"
    if final_swc.exists() and not task["recompute"]:
        if task["generate_graphics"]:
            generate_run_graphics(swc_dir, final_step, recompute=False)
        return task["n_class"], task["repeat"], "skipped"

    swc_dir.mkdir(parents=True, exist_ok=True)
    remove_swc_frames_after(swc_dir, final_step)
    schedules = build_schedules(task["n_class"], max_t_min)
    run_simu.run_sim(
        save_path=str(swc_dir),
        save_path_parameters=str(run_dir / "params.json"),
        max_t=max_t_min,
        dt=DT_MIN,
        seed=task["seed"],
        swc_string=task["swc_text"],
        box_size_contact=0.5,
        new_branch_width=INITIAL_BRANCH_WIDTH_UM,
        proba_overlap=0.0,
        persistence_length=30.0,
        new_branch_length_mean=0.1,
        new_branch_length_std=0.0,
        new_branch_angle_kappa=1.0,
        min_dist_node=0.1,
        program_type=run_simu.PROGRAM_ARFIMA,
        program_horizon=60,
        protect_initial_tree=task["protect_initial_tree"],
        schedule_branching_lambda=schedules["schedule_branching_lambda"],
        schedule_contact_memory_time=schedules["schedule_contact_memory_time"],
        schedule_contact_mean_retraction=schedules["schedule_contact_mean_retraction"],
        schedule_contact_std_retraction=schedules["schedule_contact_std_retraction"],
        schedule_gennorm_beta=None,
        schedule_gennorm_loc=None,
        schedule_gennorm_scale=None,
        arfima_d=schedules["arfima_d"],
        schedule_arfima_kappa=schedules["schedule_arfima_kappa"],
        schedule_arfima_loc=schedules["schedule_arfima_loc"],
        schedule_arfima_scale=schedules["schedule_arfima_scale"],
        schedule_palavalli_von=None,
        schedule_palavalli_voff=None,
        schedule_palavalli_kon=None,
        schedule_palavalli_koff=None,
        branching_age_dependance=schedules["branching_age_dependance"],
    )
    if not final_swc.exists():
        raise RuntimeError(f"Simulation did not produce its {max_t_min:g}-minute SWC: {run_dir}")
    if task["generate_graphics"]:
        generate_run_graphics(swc_dir, final_step, recompute=task["recompute"])
    (run_dir / "completed.json").write_text(
        json.dumps({"status": "complete", "seed": task["seed"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    return task["n_class"], task["repeat"], "done"


def metric_cache_signature(swc_paths: list[Path]) -> list[list[int | str]]:
    return [[path.name, path.stat().st_size, path.stat().st_mtime_ns] for path in swc_paths]


def compute_run_metrics(
    run_dir: Path,
    max_t_min: float,
    progress_position: int = 1,
) -> list[dict]:
    """Use exactly the four quantities computed for the existing simulations."""
    swc_dir = run_dir / "swc"
    final_step = int(round(max_t_min / DT_MIN))
    paths = sorted(
        (path for path in swc_dir.glob("*.swc") if int(path.stem) <= final_step),
        key=lambda path: int(path.stem),
    )
    if not paths or int(paths[-1].stem) != final_step:
        raise ValueError(f"Incomplete simulation: {run_dir}")

    cache_path = run_dir / "metrics.json"
    signature_path = run_dir / "metrics_signature.json"
    signature = metric_cache_signature(paths)
    progress_description = f"Metrics {'/'.join(run_dir.parts[-3:])}"
    if cache_path.exists() and signature_path.exists():
        old_signature = json.loads(signature_path.read_text(encoding="utf-8"))
        if old_signature == signature:
            progress = tqdm.tqdm(
                total=len(paths),
                initial=len(paths),
                desc=progress_description,
                unit="frame",
                position=progress_position,
                leave=True,
            )
            progress.close()
            return json.loads(cache_path.read_text(encoding="utf-8"))

    from dendrotree.nx_graph import nx_graph, metrics
    from dendrotree.tree_structure import swc_rx

    output = []
    for path in tqdm.tqdm(
        paths,
        desc=progress_description,
        unit="frame",
        position=progress_position,
        leave=True,
    ):
        graph_rx = swc_rx.swc2rx(path.read_text(encoding="utf-8"))
        graph = nx_graph.rx2nx(graph_rx)
        total_length = float(metrics.total_length(graph))
        ellipse = metrics.tree_inertia_and_equivalent_ellipse(graph)
        area = float(np.pi * ellipse["semi_minor"] * ellipse["semi_major"])
        output.append(
            {
                "time": int(path.stem),
                "total_length": total_length,
                "semi-minor_axis": float(ellipse["semi_minor"]),
                "number_of_branches": int(metrics.n_branch_points(graph)),
                "density": float(total_length / area) if area > 0 else float("nan"),
            }
        )

    cache_path.write_text(json.dumps(output) + "\n", encoding="utf-8")
    signature_path.write_text(json.dumps(signature) + "\n", encoding="utf-8")
    return output


def mean_and_std(series: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.vstack(series)
    finite_count = np.sum(np.isfinite(matrix), axis=0)
    total = np.nansum(matrix, axis=0)
    mean = np.divide(total, finite_count, out=np.full(matrix.shape[1], np.nan), where=finite_count > 0)
    centered = np.where(np.isfinite(matrix), matrix - mean, 0.0)
    variance = np.divide(
        np.sum(centered * centered, axis=0),
        finite_count,
        out=np.full(matrix.shape[1], np.nan),
        where=finite_count > 0,
    )
    return mean, np.sqrt(variance)


def summarize_metric_sequences(sequences: list[list[dict]], time_points: np.ndarray) -> dict:
    """Return mean, population SD, and finite n for each existing metric."""
    summary = {}
    for metric in METRICS:
        arrays = []
        for sequence in sequences:
            by_time = {int(entry["time"]): entry.get(metric, np.nan) for entry in sequence}
            arrays.append(np.array([by_time.get(int(t), np.nan) for t in time_points], dtype=float))
        mean, std = mean_and_std(arrays)
        matrix = np.vstack(arrays)
        summary[metric] = {
            "mean": mean,
            "std": std,
            "n": np.sum(np.isfinite(matrix), axis=0),
        }
    return summary


def load_real_metric_sequences() -> dict[str, list[list[dict]]]:
    """Load the cached in-vivo metrics used by 6_simulation_morphometrics.py."""
    if not REAL_METRICS_CACHE.exists():
        raise FileNotFoundError(
            f"Missing in-vivo morphometric cache: {REAL_METRICS_CACHE}. "
            "Run DataAnalysis/code/6_simulation_morphometrics.py first."
        )
    cached = json.loads(REAL_METRICS_CACHE.read_text(encoding="utf-8"))
    output = {}
    for n_class in ("class_I", "class_IV"):
        observations = cached.get(n_class, {}).get("real", {})
        if not observations:
            raise ValueError(f"No cached in-vivo observations for {n_class}")
        output[n_class] = list(observations.values())
    return output


def load_realistic_geometry_metric_sequences() -> dict[str, list[list[dict]]]:
    """Load metrics for ARFIMA runs initialized from experimental geometries."""
    if not REALISTIC_GEOMETRY_METRICS_CACHE.exists():
        raise FileNotFoundError(
            "Missing realistic-geometry simulation morphometric cache: "
            f"{REALISTIC_GEOMETRY_METRICS_CACHE}. Run "
            "DataAnalysis/code/6_simulation_morphometrics.py first."
        )
    cached = json.loads(
        REALISTIC_GEOMETRY_METRICS_CACHE.read_text(encoding="utf-8")
    )
    output = {}
    for n_class in ("class_I", "class_IV"):
        simulations = cached.get(n_class, {}).get("simu", {})
        if not simulations:
            raise ValueError(
                f"No realistic-geometry ARFIMA simulations cached for {n_class}"
            )
        output[n_class] = list(simulations.values())
    return output


def find_first_crossing_time(
    simulation_minutes: np.ndarray,
    mean_total_length: np.ndarray,
    target_total_length: float,
) -> tuple[float, dict]:
    """Linearly interpolate the first crossing of the experimental target."""
    finite = np.isfinite(simulation_minutes) & np.isfinite(mean_total_length)
    minutes = np.asarray(simulation_minutes[finite], dtype=float)
    lengths = np.asarray(mean_total_length[finite], dtype=float)
    if minutes.size == 0 or not np.isfinite(target_total_length):
        raise ValueError("Cannot align non-finite or empty total-length trajectories")

    for index in range(lengths.size):
        if np.isclose(lengths[index], target_total_length, rtol=0.0, atol=1e-12):
            t0 = float(minutes[index])
            return t0, {
                "lower_time_min": t0,
                "upper_time_min": t0,
                "lower_total_length_um": float(lengths[index]),
                "upper_total_length_um": float(lengths[index]),
                "interpolation_fraction": 0.0,
            }
        if index == lengths.size - 1:
            continue
        lower_delta = lengths[index] - target_total_length
        upper_delta = lengths[index + 1] - target_total_length
        if lower_delta * upper_delta < 0.0:
            fraction = float(
                (target_total_length - lengths[index])
                / (lengths[index + 1] - lengths[index])
            )
            t0 = float(minutes[index] + fraction * (minutes[index + 1] - minutes[index]))
            return t0, {
                "lower_time_min": float(minutes[index]),
                "upper_time_min": float(minutes[index + 1]),
                "lower_total_length_um": float(lengths[index]),
                "upper_total_length_um": float(lengths[index + 1]),
                "interpolation_fraction": fraction,
            }

    raise ValueError(
        "Simulated mean total length does not cross the experimental target "
        f"{target_total_length:.6g} um; simulated finite range is "
        f"[{np.min(lengths):.6g}, {np.max(lengths):.6g}] um."
    )


def summarize_individually_aligned_sequences(
    sequences: list[list[dict]],
    target_total_length: float,
    aligned_ael_times: np.ndarray,
    sequence_labels: list[str] | None = None,
) -> tuple[dict, list[dict]]:
    """Align each run's first target crossing to 16 h AEL before averaging."""
    if sequence_labels is not None and len(sequence_labels) != len(sequences):
        raise ValueError("Individual-alignment labels do not match the simulations")
    aligned_by_metric: dict[str, list[np.ndarray]] = {
        metric: [] for metric in METRICS
    }
    run_alignments = []

    for simulation_index, sequence in enumerate(sequences, start=1):
        simulation_label = (
            sequence_labels[simulation_index - 1]
            if sequence_labels is not None
            else str(simulation_index)
        )
        sequence_times_min = np.asarray(
            [float(entry["time"]) * DT_MIN for entry in sequence], dtype=float
        )
        total_lengths = np.asarray(
            [entry.get("total_length", np.nan) for entry in sequence], dtype=float
        )
        try:
            t0_min, interpolation = find_first_crossing_time(
                sequence_times_min,
                total_lengths,
                target_total_length,
            )
        except ValueError as exc:
            finite_lengths = total_lengths[np.isfinite(total_lengths)]
            run_alignments.append(
                {
                    "simulation_index": simulation_index,
                    "simulation": simulation_label,
                    "aligned": False,
                    "experimental_mean_total_length_um": target_total_length,
                    "finite_total_length_range_um": (
                        [float(np.min(finite_lengths)), float(np.max(finite_lengths))]
                        if finite_lengths.size
                        else None
                    ),
                    "reason": str(exc),
                }
            )
            continue

        source_ael_times = (
            EXPERIMENT_START_HOUR_AEL
            + (sequence_times_min - t0_min) / 60.0
        )
        for metric in METRICS:
            values = np.asarray(
                [entry.get(metric, np.nan) for entry in sequence], dtype=float
            )
            finite = np.isfinite(source_ael_times) & np.isfinite(values)
            source_times = source_ael_times[finite]
            source_values = values[finite]
            if source_times.size == 0:
                aligned_by_metric[metric].append(
                    np.full(aligned_ael_times.shape, np.nan, dtype=float)
                )
                continue
            order = np.argsort(source_times)
            aligned_by_metric[metric].append(
                np.interp(
                    aligned_ael_times,
                    source_times[order],
                    source_values[order],
                    left=np.nan,
                    right=np.nan,
                )
            )

        run_alignments.append(
            {
                "simulation_index": simulation_index,
                "simulation": simulation_label,
                "aligned": True,
                "experimental_time_ael_h": EXPERIMENT_START_HOUR_AEL,
                "experimental_mean_total_length_um": target_total_length,
                "simulation_t0_min": t0_min,
                "simulation_t0_h": t0_min / 60.0,
                **interpolation,
            }
        )

    summary = {}
    if not any(aligned_by_metric.values()):
        raise ValueError(
            "No primary-branch simulations reached the experimental total-length "
            "threshold for individual alignment"
        )
    for metric, aligned_sequences in aligned_by_metric.items():
        mean, std = mean_and_std(aligned_sequences)
        matrix = np.vstack(aligned_sequences)
        summary[metric] = {
            "mean": mean,
            "std": std,
            "n": np.sum(np.isfinite(matrix), axis=0),
        }
    return summary, run_alignments


def _save_figure_all_formats(fig, base_path: Path) -> None:
    for extension in ("png", "pdf", "svg"):
        fig.savefig(base_path.with_suffix(f".{extension}"), bbox_inches="tight")


def _plot_metric_panel(
    plt,
    project_style,
    simulation_summary: dict,
    simulation_x: dict[str, np.ndarray],
    x_label: str,
    base_path: Path,
    real_summary: dict | None = None,
    real_x: np.ndarray | None = None,
    realistic_geometry_summary: dict | None = None,
    realistic_geometry_x: np.ndarray | None = None,
    x_limits: tuple[float, float] | None = None,
    scale_y_to_window: bool = False,
) -> None:
    base_size = (project_style.mm_to_in(50), project_style.mm_to_in(50))
    fig, axes = plt.subplots(2, 4, figsize=(base_size[0] * 4, base_size[1] * 2))
    colors = {"class_I": "tab:green", "class_IV": "tab:pink"}
    labels = {"class_I": "Class I", "class_IV": "Class IV"}

    for row, n_class in enumerate(("class_I", "class_IV")):
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]
            simulated = simulation_summary[n_class][metric]
            x_sim = simulation_x[n_class]
            ax.plot(x_sim, simulated["mean"], color=colors[n_class], label="Primary-only ARFIMA")
            ax.fill_between(
                x_sim,
                simulated["mean"] - simulated["std"],
                simulated["mean"] + simulated["std"],
                color=colors[n_class],
                alpha=0.15,
            )
            if real_summary is not None:
                measured = real_summary[n_class][metric]
                ax.plot(real_x, measured["mean"], color="black", label="In vivo")
                ax.fill_between(
                    real_x,
                    measured["mean"] - measured["std"],
                    measured["mean"] + measured["std"],
                    color="black",
                    alpha=0.15,
                )
            if realistic_geometry_summary is not None:
                realistic = realistic_geometry_summary[n_class][metric]
                ax.plot(
                    realistic_geometry_x,
                    realistic["mean"],
                    color="tab:blue",
                    label="Subdiffusive, realistic geometry",
                )
                ax.fill_between(
                    realistic_geometry_x,
                    realistic["mean"] - realistic["std"],
                    realistic["mean"] + realistic["std"],
                    color="tab:blue",
                    alpha=0.15,
                )
            if x_limits is not None:
                ax.set_xlim(*x_limits)
            if scale_y_to_window:
                if x_limits is None or real_summary is None or real_x is None:
                    raise ValueError(
                        "Windowed y-axis scaling requires x limits and in-vivo data"
                    )
                envelope_values_in_window = []
                for x_values, summary_values in (
                    (x_sim, simulated),
                    (real_x, measured),
                    *(
                        ((realistic_geometry_x, realistic),)
                        if realistic_geometry_summary is not None
                        else ()
                    ),
                ):
                    x_values = np.asarray(x_values, dtype=float)
                    mean_values = np.asarray(summary_values["mean"], dtype=float)
                    std_values = np.asarray(summary_values["std"], dtype=float)
                    in_window = (
                        (x_values >= x_limits[0])
                        & (x_values <= x_limits[1])
                        & np.isfinite(mean_values)
                        & np.isfinite(std_values)
                    )
                    envelope_values_in_window.extend(
                        mean_values[in_window] - std_values[in_window]
                    )
                    envelope_values_in_window.extend(
                        mean_values[in_window] + std_values[in_window]
                    )
                if envelope_values_in_window:
                    y_min = float(np.min(envelope_values_in_window))
                    y_max = float(np.max(envelope_values_in_window))
                    if np.isclose(y_min, y_max):
                        padding = max(abs(y_min) * 0.05, 0.5)
                        y_min -= padding
                        y_max += padding
                    ax.set_ylim(y_min, y_max)
            ax.set_xlabel(x_label)
            ax.set_ylabel(METRIC_LABELS[metric])
            ax.set_box_aspect(1)
            if col == 0:
                ax.set_title(labels[n_class])

    axes[-1, -1].legend(frameon=False)
    fig.tight_layout()
    _save_figure_all_formats(fig, base_path)
    plt.close(fig)


def _summary_rows(group: str, n_class: str, time_values: np.ndarray, summary: dict) -> list[dict]:
    rows = []
    for metric in METRICS:
        values = summary[metric]
        for time_value, mean_value, std_value, count in zip(
            time_values, values["mean"], values["std"], values["n"]
        ):
            rows.append(
                {
                    "group": group,
                    "class": n_class,
                    "metric": metric,
                    "time": float(time_value),
                    "mean": None if not np.isfinite(mean_value) else float(mean_value),
                    "std": None if not np.isfinite(std_value) else float(std_value),
                    "n": int(count),
                }
            )
    return rows


def plot_metrics(tasks: list[dict], max_workers: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dendrogenesis import project_style

    project_style.set_style()
    by_class: dict[str, list[list[dict]]] = {"class_I": [], "class_IV": []}
    run_labels_by_class: dict[str, list[str]] = {"class_I": [], "class_IV": []}
    completed_tasks = []
    for task in tasks:
        run_dir = Path(task["run_dir"])
        final_step = int(round(float(task["max_t_min"]) / DT_MIN))
        if (run_dir / "swc" / f"{final_step}.swc").exists():
            completed_tasks.append(task)

    expected = N_SIMULATIONS_PER_CLASS
    completed_counts = {
        n_class: sum(task["n_class"] == n_class for task in completed_tasks)
        for n_class in ("class_I", "class_IV")
    }
    if any(count != expected for count in completed_counts.values()):
        raise ValueError(
            f"Morphometric computation requires {expected} completed runs per class; "
            f"found {completed_counts}"
        )

    if max_workers == 1:
        for task_index, task in enumerate(
            tqdm.tqdm(completed_tasks, desc="Morphometrics", unit="run", position=0)
        ):
            metrics = compute_run_metrics(
                Path(task["run_dir"]),
                float(task["max_t_min"]),
                task_index + 1,
            )
            by_class[task["n_class"]].append(metrics)
            run_labels_by_class[task["n_class"]].append(Path(task["run_dir"]).name)
    else:
        with ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=mp.get_context("spawn"),
        ) as pool:
            future_to_task = {
                pool.submit(
                    compute_run_metrics,
                    Path(task["run_dir"]),
                    float(task["max_t_min"]),
                    task_index + 1,
                ): task
                for task_index, task in enumerate(completed_tasks)
            }
            for future in tqdm.tqdm(
                as_completed(future_to_task),
                total=len(future_to_task),
                desc="Morphometrics",
                unit="run",
                position=0,
            ):
                task = future_to_task[future]
                by_class[task["n_class"]].append(future.result())
                run_labels_by_class[task["n_class"]].append(
                    Path(task["run_dir"]).name
                )

    counts = {key: len(value) for key, value in by_class.items()}
    if any(count != expected for count in counts.values()):
        raise ValueError(f"Plotting requires {expected} completed runs per class; found {counts}")

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    class_max_t_min = {}
    for n_class in ("class_I", "class_IV"):
        durations = {
            float(task["max_t_min"])
            for task in completed_tasks
            if task["n_class"] == n_class
        }
        if len(durations) != 1:
            raise ValueError(f"Expected one simulation duration for {n_class}; found {durations}")
        class_max_t_min[n_class] = durations.pop()

    simulation_time_points = {
        n_class: np.arange(int(round(class_max_t_min[n_class] / DT_MIN)) + 1)
        for n_class in ("class_I", "class_IV")
    }
    simulation_summary = {
        n_class: summarize_metric_sequences(
            by_class[n_class],
            simulation_time_points[n_class],
        )
        for n_class in ("class_I", "class_IV")
    }
    simulation_relative_x = {
        n_class: simulation_time_points[n_class] * DT_MIN / 60.0
        for n_class in ("class_I", "class_IV")
    }
    duration_tag = (
        f"classI_{class_max_t_min['class_I'] / 60.0:g}h_"
        f"classIV_{class_max_t_min['class_IV'] / 60.0:g}h"
    )
    _plot_metric_panel(
        plt,
        project_style,
        simulation_summary,
        simulation_relative_x,
        "Time since initialization (h)",
        PLOT_DIR / f"primary_branch_{duration_tag}_morphometrics_simulation_time",
    )

    real_sequences = load_real_metric_sequences()
    real_time_points = np.arange(EXPERIMENT_COMPARISON_MIN)
    real_summary = {
        n_class: summarize_metric_sequences(real_sequences[n_class], real_time_points)
        for n_class in ("class_I", "class_IV")
    }
    real_ael = EXPERIMENT_START_HOUR_AEL + real_time_points / 60.0

    alignment = {}
    simulation_aligned_x = {}
    for n_class in ("class_I", "class_IV"):
        experimental_target = float(real_summary[n_class]["total_length"]["mean"][0])
        t0_min, interpolation = find_first_crossing_time(
            simulation_time_points[n_class] * DT_MIN,
            simulation_summary[n_class]["total_length"]["mean"],
            experimental_target,
        )
        simulation_aligned_x[n_class] = (
            EXPERIMENT_START_HOUR_AEL
            + (simulation_time_points[n_class] * DT_MIN - t0_min) / 60.0
        )
        alignment[n_class] = {
            "experimental_time_ael_h": EXPERIMENT_START_HOUR_AEL,
            "experimental_mean_total_length_um": experimental_target,
            "experimental_n_at_t0": int(real_summary[n_class]["total_length"]["n"][0]),
            "simulation_t0_min": t0_min,
            "simulation_t0_h": t0_min / 60.0,
            **interpolation,
        }
        print(
            f"{n_class}: simulated t0={t0_min:.3f} min maps to "
            f"{EXPERIMENT_START_HOUR_AEL:g} h AEL "
            f"(in-vivo mean total length={experimental_target:.3f} um)"
        )

    _plot_metric_panel(
        plt,
        project_style,
        simulation_summary,
        simulation_aligned_x,
        "Time (h AEL)",
        PLOT_DIR / f"primary_branch_{duration_tag}_morphometrics_aligned_in_vivo",
        real_summary=real_summary,
        real_x=real_ael,
    )
    _plot_metric_panel(
        plt,
        project_style,
        simulation_summary,
        simulation_aligned_x,
        "Time (h AEL)",
        PLOT_DIR
        / f"primary_branch_{duration_tag}_morphometrics_aligned_in_vivo_16h_to_21h",
        real_summary=real_summary,
        real_x=real_ael,
        x_limits=(EXPERIMENT_START_HOUR_AEL, EXPERIMENT_END_HOUR_AEL),
        scale_y_to_window=True,
    )

    realistic_geometry_sequences = load_realistic_geometry_metric_sequences()
    realistic_geometry_summary = {
        n_class: summarize_metric_sequences(
            realistic_geometry_sequences[n_class], real_time_points
        )
        for n_class in ("class_I", "class_IV")
    }
    _plot_metric_panel(
        plt,
        project_style,
        simulation_summary,
        simulation_aligned_x,
        "Time (h AEL)",
        PLOT_DIR
        / (
            f"primary_branch_{duration_tag}_morphometrics_aligned_in_vivo_"
            "realistic_geometry_16h_to_21h"
        ),
        real_summary=real_summary,
        real_x=real_ael,
        realistic_geometry_summary=realistic_geometry_summary,
        realistic_geometry_x=real_ael,
        x_limits=(EXPERIMENT_START_HOUR_AEL, EXPERIMENT_END_HOUR_AEL),
        scale_y_to_window=True,
    )

    individually_aligned_summary = {}
    individual_alignment = {}
    for n_class in ("class_I", "class_IV"):
        experimental_target = float(
            real_summary[n_class]["total_length"]["mean"][0]
        )
        (
            individually_aligned_summary[n_class],
            individual_alignment[n_class],
        ) = summarize_individually_aligned_sequences(
            by_class[n_class],
            experimental_target,
            real_ael,
            run_labels_by_class[n_class],
        )
        aligned_runs = [
            run for run in individual_alignment[n_class] if run["aligned"]
        ]
        skipped_runs = [
            run for run in individual_alignment[n_class] if not run["aligned"]
        ]
        print(
            f"{n_class}: individually aligned {len(aligned_runs)}/"
            f"{len(individual_alignment[n_class])} primary-branch simulations; "
            f"skipped {len(skipped_runs)} that did not reach "
            f"{experimental_target:.3f} um."
        )
        if skipped_runs:
            skipped_labels = ", ".join(run["simulation"] for run in skipped_runs)
            print(f"{n_class}: skipped simulations: {skipped_labels}")
    individually_aligned_x = {
        n_class: real_ael for n_class in ("class_I", "class_IV")
    }

    _plot_metric_panel(
        plt,
        project_style,
        individually_aligned_summary,
        individually_aligned_x,
        "Time (h AEL)",
        PLOT_DIR
        / (
            f"primary_branch_{duration_tag}_morphometrics_individually_aligned_"
            "in_vivo_16h_to_21h"
        ),
        real_summary=real_summary,
        real_x=real_ael,
        x_limits=(EXPERIMENT_START_HOUR_AEL, EXPERIMENT_END_HOUR_AEL),
        scale_y_to_window=True,
    )

    _plot_metric_panel(
        plt,
        project_style,
        individually_aligned_summary,
        individually_aligned_x,
        "Time (h) AEL",
        PLOT_DIR
        / (
            f"primary_branch_{duration_tag}_morphometrics_individually_aligned_"
            "in_vivo_realistic_geometry_16h_to_21h"
        ),
        real_summary=real_summary,
        real_x=real_ael,
        realistic_geometry_summary=realistic_geometry_summary,
        realistic_geometry_x=real_ael,
        x_limits=(EXPERIMENT_START_HOUR_AEL, EXPERIMENT_END_HOUR_AEL),
        scale_y_to_window=True,
    )

    simulation_rows = []
    real_rows = []
    for n_class in ("class_I", "class_IV"):
        simulation_rows.extend(
            _summary_rows(
                "primary_only_simulation",
                n_class,
                simulation_time_points[n_class] * DT_MIN,
                simulation_summary[n_class],
            )
        )
        real_rows.extend(
            _summary_rows("in_vivo", n_class, real_time_points, real_summary[n_class])
        )
    (PLOT_DIR / f"primary_branch_{duration_tag}_morphometrics_mean_std.json").write_text(
        json.dumps({"simulation": simulation_rows, "in_vivo": real_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    (PLOT_DIR / f"primary_branch_{duration_tag}_alignment.json").write_text(
        json.dumps(
            {
                "definition": (
                    "For each class, the first linearly interpolated crossing of the simulated "
                    "mean total length with the in-vivo mean total length at 16 h AEL."
                ),
                "real_metrics_cache": str(REAL_METRICS_CACHE),
                "realistic_geometry_metrics_cache": str(
                    REALISTIC_GEOMETRY_METRICS_CACHE
                ),
                "in_vivo_comparison_duration_min": EXPERIMENT_COMPARISON_MIN,
                "alignment": alignment,
                "individual_alignment_definition": (
                    "For each primary-branch simulation independently, the first "
                    "linearly interpolated crossing of the in-vivo mean total length "
                    "at 16 h AEL is mapped to 16 h AEL before ensemble statistics "
                    "are calculated."
                ),
                "individual_alignment": individual_alignment,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def write_batch_config(tasks: list[dict]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config = {
        "model": "ARFIMA_zero_drift",
        "max_t_min": {
            n_class: float(next(
                task["max_t_min"] for task in tasks if task["n_class"] == n_class
            ))
            for n_class in ("class_I", "class_IV")
        },
        "dt_min": DT_MIN,
        "n_simulations_per_class": N_SIMULATIONS_PER_CLASS,
        "base_seed": BASE_SEED,
        "generate_graphics": bool(tasks[0]["generate_graphics"]) if tasks else False,
        "initializations": {
            "class_I": {
                "primary_count": CLASS_I_PRIMARY_COUNT,
                "primary_length_um": CLASS_I_PRIMARY_LENGTH_UM,
                "protect_initial_tree": PROTECT_CLASS_I_INITIAL_TREE,
            },
            "class_IV": {
                "primary_count": CLASS_IV_PRIMARY_COUNT,
                "primary_length_um": CLASS_IV_PRIMARY_LENGTH_UM,
                "protect_initial_tree": False,
            },
        },
        "alpha": {"class_I": 0.46, "class_IV": 0.99522},
        "lambda_per_um_per_min": LAMBDA_PER_UM_PER_MIN,
        "sigma_std_um": SIGMA_STD_UM,
        "schedule_policy": "lambda and sigma held at the first value of their original schedules",
        "metrics": list(METRICS),
        "runs": [
            {
                "class": task["n_class"],
                "repeat": task["repeat"],
                "seed": task["seed"],
                "max_t_min": task["max_t_min"],
                "protect_initial_tree": task["protect_initial_tree"],
                "run_dir": task["run_dir"],
            }
            for task in tasks
        ],
    }
    (OUTPUT_DIR / "batch_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate and list the batch without writing files.")
    parser.add_argument("--plot-only", action="store_true", help="Skip simulation and regenerate metrics/plots.")
    parser.add_argument("--no-plot", action="store_true", help="Run simulations without postprocessing.")
    parser.add_argument("--recompute", action="store_true", help="Rerun simulations even when the final SWC exists.")
    parser.add_argument(
        "--graphics",
        action=argparse.BooleanOptionalAction,
        default=GENERATE_GRAPHICS,
        help="Generate an MP4 for every completed SWC sequence (default: %(default)s).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=MAX_WORKERS,
        help="Parallel workers for simulations and morphometric computation (default: %(default)s).",
    )
    parser.add_argument(
        "--class-i-hours",
        type=float,
        default=CLASS_I_RUN_HOURS,
        help="Class-I simulation duration in hours (default: %(default)s).",
    )
    parser.add_argument(
        "--class-iv-hours",
        type=float,
        default=CLASS_IV_RUN_HOURS,
        help="Class-IV simulation duration in hours (default: %(default)s).",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.plot_only and args.no_plot:
        parser.error("--plot-only and --no-plot cannot be combined")
    for option, hours in (
        ("--class-i-hours", args.class_i_hours),
        ("--class-iv-hours", args.class_iv_hours),
    ):
        if not np.isfinite(hours) or hours <= 0:
            parser.error(f"{option} must be positive and finite")
        steps = hours * 60.0 / DT_MIN
        if not np.isclose(steps, round(steps), rtol=0.0, atol=1e-9):
            parser.error(f"{option} must align with the {DT_MIN:g}-minute simulation step")

    class_i_max_t_min = args.class_i_hours * 60.0
    class_iv_max_t_min = args.class_iv_hours * 60.0
    tasks = build_tasks(
        RECOMPUTE or args.recompute,
        args.graphics,
        class_i_max_t_min,
        class_iv_max_t_min,
    )
    print(
        f"Primary-only ARFIMA batch: {len(tasks)} runs; "
        f"class I duration={args.class_i_hours:g} h, "
        f"class IV duration={args.class_iv_hours:g} h; "
        f"class I={CLASS_I_PRIMARY_COUNT} x {CLASS_I_PRIMARY_LENGTH_UM:g} um, "
        f"class IV={CLASS_IV_PRIMARY_COUNT} x {CLASS_IV_PRIMARY_LENGTH_UM:g} um; "
        f"graphics={args.graphics}"
    )
    print(f"Output: {OUTPUT_DIR}")
    if args.dry_run:
        for task in tasks:
            print(task["n_class"], task["repeat"], task["seed"], task["run_dir"])
        return

    write_batch_config(tasks)
    if not args.plot_only:
        started = time.monotonic()
        results = []
        if args.workers == 1:
            for task in tqdm.tqdm(tasks, desc="Simulations", unit="run"):
                result = run_one(task)
                results.append(result)
                tqdm.tqdm.write(str(result))
        else:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
                futures = [pool.submit(run_one, task) for task in tasks]
                for future in tqdm.tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc="Simulations",
                    unit="run",
                ):
                    result = future.result()
                    results.append(result)
                    tqdm.tqdm.write(str(result))
        print(f"Completed batch dispatch in {(time.monotonic() - started) / 60.0:.1f} min")

    if not args.no_plot:
        plot_metrics(tasks, max_workers=args.workers)
        print(f"Plots and summary: {PLOT_DIR}")


if __name__ == "__main__":
    main()
