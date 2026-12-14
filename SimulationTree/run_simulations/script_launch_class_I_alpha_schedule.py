"""Launch class I ARFIMA simulations with an editable developmental alpha schedule.

Run this file from any directory. --dry-run lists the batch without simulating;
--smoke-test runs one six-minute simulation in a temporary directory.
"""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import sys
import tempfile

SIMULATION_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SIMULATION_DIR.parent
for source in (SIMULATION_DIR / "src", REPO_DIR / "DendroTree" / "src"):
    sys.path.insert(0, str(source))

import numpy as np
from numba import njit
from simulation_tree import run_simu, graphics
from script_launch_parameters_variation import build_base_arfima_zero_drift_schedules


# EDIT THE SIMULATION SETTINGS HERE.
# The first start is simulation time zero; each alpha holds until the next start.
# 18.5 hours AEL means 18h30. These defaults use the experimental time-bin means.
ALPHA_START_HOURS_AEL = [16.0, 18.5]
ALPHA_VALUES = [0.6, 0.3]
END_HOUR_AEL = 21.0
DT_MIN = 1.0
PROGRAM_HORIZON = 60
# Accept whole ARFIMA programs only when their first increment is positive.
# Applied once per lineage; contact retraction still overrides this choice.
POSITIVE_START_NEW_BRANCHES = True
POSITIVE_START_INITIAL_TIPS = True
POSITIVE_START_MAX_ATTEMPTS = 1000
N_SIMULATIONS_PER_START = 2
BASE_SEED = 1234
MAX_WORKERS = 5
GENERATE_MOVIES = True
STARTING_MORPHOLOGIES = None  # None = all class I names, or a list of names.
STARTING_SWC_PATH = SIMULATION_DIR / "run_simulations" / "all_swc.json"
OUTPUT_DIR = SIMULATION_DIR / "simulation_result_alpha_schedule"
RUN_NAME = "class_I_alpha_schedule"


@njit
def seed_numba(seed):
    # Numba's random generator is separate from NumPy's Python-side generator.
    np.random.seed(seed)


def build_config(starts, alphas, end_hour, dt):
    starts = np.asarray(starts, dtype=float)
    if starts.ndim != 1 or starts.size == 0 or not np.all(np.isfinite(starts)):
        raise ValueError("ALPHA_START_HOURS_AEL must be a nonempty list of finite hours.")
    if not np.isfinite(end_hour) or end_hour <= starts[-1]:
        raise ValueError("END_HOUR_AEL must be later than the last alpha start.")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("DT_MIN must be positive and finite.")
    minutes = (starts - starts[0]) * 60.0
    max_t = float((end_hour - starts[0]) * 60.0)
    # Reject boundaries between simulation steps instead of silently rounding.
    step_positions = np.r_[minutes, max_t] / dt
    if not np.allclose(step_positions, np.round(step_positions), rtol=0, atol=1e-8):
        raise ValueError("Alpha boundaries and end time must align with DT_MIN.")
    minutes = np.round(minutes / dt) * dt
    max_t = float(round(max_t / dt) * dt)
    schedule = (minutes.tolist(), list(alphas))
    run_simu.alpha_schedule_to_d(schedule, np.array([0.0]))
    for name, value in [("PROGRAM_HORIZON", PROGRAM_HORIZON),
                        ("N_SIMULATIONS_PER_START", N_SIMULATIONS_PER_START),
                        ("MAX_WORKERS", MAX_WORKERS)]:
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not isinstance(POSITIVE_START_MAX_ATTEMPTS, int) or POSITIVE_START_MAX_ATTEMPTS < 1:
        raise ValueError("POSITIVE_START_MAX_ATTEMPTS must be a positive integer.")
    schedules = build_base_arfima_zero_drift_schedules("class_I", max_t)
    schedules["arfima_d"] = None  # The alpha schedule overrides the scalar parameter.
    return dict(start_hours_ael=starts.tolist(), alpha_values=list(alphas),
                end_hour_ael=end_hour, schedule_arfima_alpha=schedule,
                max_t=max_t, dt=dt, program_horizon=PROGRAM_HORIZON,
                positive_start_new_branches=POSITIVE_START_NEW_BRANCHES,
                positive_start_initial_tips=POSITIVE_START_INITIAL_TIPS,
                positive_start_max_attempts=POSITIVE_START_MAX_ATTEMPTS,
                base_seed=BASE_SEED, schedules=schedules)


def run_one(task):
    config, swc_text, folder, seed = task
    folder = Path(folder)
    marker = folder / "completed.json"
    if marker.exists():
        return f"Skipped completed simulation: {folder}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "launcher_config.json").write_text(json.dumps(config, indent=2) + "\n")
    seed_numba(seed)
    run_simu.run_sim(
        save_path=str(folder / "swc"), save_path_parameters=str(folder / "params.json"),
        max_t=config["max_t"], dt=config["dt"], seed=seed, swc_string=swc_text,
        box_size_contact=0.5, new_branch_width=0.5, proba_overlap=0.0,
        persistence_length=30.0, new_branch_length_mean=0.01,#0.1
        new_branch_length_std=0.0, new_branch_angle_kappa=1.0, min_dist_node=0.1,
        program_type=run_simu.PROGRAM_ARFIMA, program_horizon=config["program_horizon"],
        positive_start_new_branches=config["positive_start_new_branches"],
        positive_start_initial_tips=config["positive_start_initial_tips"],
        positive_start_max_attempts=config["positive_start_max_attempts"],
        schedule_arfima_alpha=config["schedule_arfima_alpha"], **config["schedules"],
    )
    if config["generate_movies"]:
        for swc_folder, paths in graphics.collect_swc_folders([str(folder)]).items():
            graphics.make_movie_for_folder(swc_folder, paths)
    marker.write_text(json.dumps(dict(seed=seed, status="complete"), indent=2) + "\n")
    return f"Completed: {folder}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    starts, alphas, end = ALPHA_START_HOURS_AEL, ALPHA_VALUES, END_HOUR_AEL
    dt, repeats, workers = DT_MIN, N_SIMULATIONS_PER_START, MAX_WORKERS
    output = OUTPUT_DIR
    if args.smoke_test:
        starts, alphas, end = [16.0, 16.05], [0.3745, 0.4522], 16.1
        dt, repeats, workers = 1.0, 1, 1
        output = Path(tempfile.mkdtemp(prefix="class-I-alpha-smoke-"))
    config = build_config(starts, alphas, end, dt)
    config["generate_movies"] = GENERATE_MOVIES and not args.smoke_test
    morphologies = json.loads(STARTING_SWC_PATH.read_text())["class_I"]
    names = sorted(morphologies) if STARTING_MORPHOLOGIES is None else list(STARTING_MORPHOLOGIES)
    if not names or len(names) != len(set(names)) or any(n not in morphologies for n in names):
        raise ValueError("Select distinct, existing class I morphology names.")
    if args.smoke_test:
        names = names[:1]
    # Changed settings or input morphology get separate output directories.
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    tasks = []
    for name in names:
        swc_text = morphologies[name]
        morphology_hash = hashlib.sha256(swc_text.encode()).hexdigest()[:12]
        for repeat in range(repeats):
            seed_key = f"{BASE_SEED}:{name}:{repeat}".encode()
            seed = int.from_bytes(hashlib.sha256(seed_key).digest()[:4], "little")
            folder = output / f"{RUN_NAME}_{config_hash}" / f"{name}_{morphology_hash}" / str(repeat)
            tasks.append((config, swc_text, str(folder), seed))
    print(f"Class I alpha schedule (hours AEL): {list(zip(starts, alphas))}; end={end}")
    print(f"{len(tasks)} simulations; output: {output / f'{RUN_NAME}_{config_hash}'}")
    if args.dry_run:
        return
    if workers == 1:
        for task in tasks:
            print(run_one(task))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            for future in as_completed([pool.submit(run_one, task) for task in tasks]):
                print(future.result())


if __name__ == "__main__":
    main()
