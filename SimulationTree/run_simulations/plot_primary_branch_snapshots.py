"""Plot representative primary-branch simulations at start, 16 h, and 21 h AEL.

The 16 h AEL time is taken from the per-simulation alignment produced by
``script_launch_primary_branch_test.py``.  The 21 h snapshot is 300 minutes
later.  By default, the aligned run closest to the class-level alignment is
selected independently for class I and class IV.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


SIMULATION_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SIMULATION_DIR.parent
for source in (
    SIMULATION_DIR / "src",
    REPO_DIR / "DataAnalysis",
    REPO_DIR / "DataAnalysis" / "src",
):
    sys.path.insert(0, str(source))


CLASS_LABELS = {"class_I": "Class I", "class_IV": "Class IV"}
DEFAULT_RESULT_DIR = (
    SIMULATION_DIR / "simulation_result_primary_branches" / "ARFIMA_zero_drift"
)
DEFAULT_OUTPUT_STEM = "primary_branch_structure_snapshots_start_16h_21h"
SCALEBAR_LENGTH_UM = 10.0
MINUTES_16H_TO_21H = 300


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=DEFAULT_RESULT_DIR,
        help="Model result directory containing class_I, class_IV, and plots.",
    )
    parser.add_argument(
        "--class-i-run",
        help="Run directory name to use for class I (default: select automatically).",
    )
    parser.add_argument(
        "--class-iv-run",
        help="Run directory name to use for class IV (default: select automatically).",
    )
    parser.add_argument(
        "--output-stem",
        type=Path,
        help=(
            "Output path without extension (default: RESULT_DIR/plots/"
            f"{DEFAULT_OUTPUT_STEM})."
        ),
    )
    parser.add_argument("--dpi", type=int, default=500, help="PNG resolution.")
    return parser.parse_args()


def find_alignment_file(result_dir: Path) -> Path:
    candidates = sorted((result_dir / "plots").glob("*_alignment.json"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one alignment JSON in {result_dir / 'plots'}, found {len(candidates)}"
        )
    return candidates[0]


def find_initialization_dir(result_dir: Path, n_class: str) -> Path:
    candidates = sorted(path for path in (result_dir / n_class).iterdir() if path.is_dir())
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one initialization directory in {result_dir / n_class}, "
            f"found {len(candidates)}"
        )
    return candidates[0]


def aligned_runs(alignment: dict, n_class: str) -> dict[str, dict]:
    return {
        str(item["simulation"]): item
        for item in alignment["individual_alignment"][n_class]
        if item.get("aligned", False)
    }


def snapshot_steps(item: dict) -> tuple[int, int, int]:
    t16 = float(item["simulation_t0_min"])
    return 0, int(round(t16)), int(round(t16 + MINUTES_16H_TO_21H))


def select_run(
    result_dir: Path,
    alignment: dict,
    n_class: str,
    requested_run: str | None,
) -> tuple[Path, dict]:
    initialization_dir = find_initialization_dir(result_dir, n_class)
    entries = aligned_runs(alignment, n_class)

    if requested_run is not None:
        if requested_run not in entries:
            raise ValueError(
                f"Run {requested_run!r} is not aligned for {n_class}; "
                f"available aligned runs: {', '.join(sorted(entries))}"
            )
        run_names = [requested_run]
    else:
        ensemble_t16 = float(alignment["alignment"][n_class]["simulation_t0_min"])
        run_names = sorted(
            entries,
            key=lambda name: abs(float(entries[name]["simulation_t0_min"]) - ensemble_t16),
        )

    for run_name in run_names:
        run_dir = initialization_dir / run_name
        steps = snapshot_steps(entries[run_name])
        if all((run_dir / "swc" / f"{step}.swc").is_file() for step in steps):
            return run_dir, entries[run_name]

    qualifier = f"requested run {requested_run}" if requested_run is not None else "aligned runs"
    raise FileNotFoundError(f"No complete start/16 h/21 h snapshots found among {qualifier}")


def load_centered_tree(path: Path):
    """Read an SWC and return centered/rotated line segments and positions."""
    raw_positions: dict[int, complex] = {}
    parents: dict[int, int] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        columns = line.split()
        if len(columns) < 7:
            raise ValueError(f"Malformed SWC row at {path}:{line_number}")
        node = int(columns[0])
        raw_positions[node] = float(columns[2]) + 1j * float(columns[3])
        parents[node] = int(columns[6])

    roots = [node for node, parent in parents.items() if parent == -1]
    if len(roots) != 1:
        raise ValueError(f"Expected one SWC root in {path}, found {len(roots)}")
    root_position = raw_positions[roots[0]]
    positions = {
        node: -1j * (position - root_position) for node, position in raw_positions.items()
    }
    segments = []
    for node, parent in parents.items():
        if parent == -1:
            continue
        if parent not in positions:
            raise ValueError(f"Node {node} refers to absent parent {parent} in {path}")
        segments.append(
            [
                (positions[parent].real, positions[parent].imag),
                (positions[node].real, positions[node].imag),
            ]
        )
    return np.asarray(segments, dtype=float), np.asarray(list(positions.values()), dtype=complex)


def square_limits(position_sets: list[np.ndarray], margin_fraction: float = 0.08):
    points = np.concatenate(position_sets)
    x_min, x_max = float(points.real.min()), float(points.real.max())
    y_min, y_max = float(points.imag.min()), float(points.imag.max())
    center_x, center_y = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
    span = max(x_max - x_min, y_max - y_min, SCALEBAR_LENGTH_UM * 1.5)
    half_span = 0.5 * span * (1.0 + 2.0 * margin_fraction)
    return (
        (center_x - half_span, center_x + half_span),
        (center_y - half_span, center_y + half_span),
    )


def add_scalebar(ax, length_um: float = SCALEBAR_LENGTH_UM) -> None:
    """Add the lower-right scale bar used by the simulation snapshot figures."""
    data_width = abs(ax.get_xlim()[1] - ax.get_xlim()[0])
    width_axes = length_um / data_width
    right = 0.98
    ax.plot(
        [right - width_axes, right],
        [0.06, 0.06],
        transform=ax.transAxes,
        color="black",
        linewidth=3.0,
        solid_capstyle="butt",
        clip_on=False,
    )
    ax.text(
        right - width_axes / 2.0,
        0.085,
        rf"{length_um:g} $\mu$m",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
    )


def limits_with_span(limits, span: float):
    """Keep the field center but replace its square width/height."""
    x_limits, y_limits = limits
    center_x = 0.5 * (x_limits[0] + x_limits[1])
    center_y = 0.5 * (y_limits[0] + y_limits[1])
    half_span = 0.5 * span
    return (
        (center_x - half_span, center_x + half_span),
        (center_y - half_span, center_y + half_span),
    )


def make_figure(result_dir: Path, requested_runs: dict[str, str | None], output_stem: Path, dpi: int):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    import project_style

    project_style.set_style()
    alignment_path = find_alignment_file(result_dir)
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))

    selected = {}
    for n_class in ("class_I", "class_IV"):
        run_dir, alignment_item = select_run(
            result_dir, alignment, n_class, requested_runs[n_class]
        )
        steps = snapshot_steps(alignment_item)
        segments_and_positions = [
            load_centered_tree(run_dir / "swc" / f"{step}.swc") for step in steps
        ]
        selected[n_class] = {
            "run_dir": run_dir,
            "alignment": alignment_item,
            "steps": steps,
            "segments": [item[0] for item in segments_and_positions],
            "positions": [item[1] for item in segments_and_positions],
        }

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    native_limits = {
        n_class: square_limits(selected[n_class]["positions"])
        for n_class in ("class_I", "class_IV")
    }
    class_iv_span = native_limits["class_IV"][0][1] - native_limits["class_IV"][0][0]
    shared_scale_limits = {
        n_class: limits_with_span(native_limits[n_class], class_iv_span)
        for n_class in ("class_I", "class_IV")
    }

    def render_figure(limits_by_class, figure_stem: Path) -> None:
        fig, axes = plt.subplots(
            2,
            3,
            figsize=(project_style.mm_to_in(183), project_style.mm_to_in(115)),
            constrained_layout=True,
        )
        column_titles = ["Simulation start", "Estimated 16 h AEL", "Estimated 21 h AEL"]
        for column, title in enumerate(column_titles):
            axes[0, column].set_title(title)

        for row, n_class in enumerate(("class_I", "class_IV")):
            item = selected[n_class]
            x_limits, y_limits = limits_by_class[n_class]
            for ax, segments in zip(axes[row], item["segments"]):
                ax.add_collection(LineCollection(segments, colors="black", linewidths=0.8))
                ax.set_xlim(*x_limits)
                ax.set_ylim(*y_limits)
                ax.set_aspect("equal", adjustable="box")
                ax.set_box_aspect(1.0)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                add_scalebar(ax)

            axes[row, 0].text(
                -0.08,
                0.5,
                CLASS_LABELS[n_class],
                transform=axes[row, 0].transAxes,
                ha="right",
                va="center",
                rotation=90,
                fontweight="bold",
            )

        for extension in ("png", "pdf", "svg"):
            output_path = figure_stem.with_suffix(f".{extension}")
            fig.savefig(output_path, dpi=dpi)
            print(f"Saved {output_path}")
        plt.close(fig)

    render_figure(native_limits, output_stem)
    shared_scale_stem = output_stem.with_name(output_stem.name + "_class_IV_scale")
    render_figure(shared_scale_limits, shared_scale_stem)

    metadata = {
        "alignment_file": str(alignment_path),
        "selection_rule": (
            "Aligned run whose individual 16 h crossing is closest to the class-level "
            "crossing and which contains all requested snapshots."
        ),
        "figure_versions": {
            "native_row_scales": str(output_stem),
            "class_IV_scale_for_both_rows": str(shared_scale_stem),
        },
        "snapshots": {},
    }
    for n_class, item in selected.items():
        t16 = float(item["alignment"]["simulation_t0_min"])
        metadata["snapshots"][n_class] = {
            "run_dir": str(item["run_dir"]),
            "estimated_16h_simulation_time_min": t16,
            "plotted_steps_min": list(item["steps"]),
        }
    metadata_path = output_stem.with_name(output_stem.name + "_metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {metadata_path}")


def main() -> None:
    args = parse_args()
    result_dir = args.result_dir.resolve()
    output_stem = (
        args.output_stem.resolve()
        if args.output_stem is not None
        else result_dir / "plots" / DEFAULT_OUTPUT_STEM
    )
    make_figure(
        result_dir,
        {"class_I": args.class_i_run, "class_IV": args.class_iv_run},
        output_stem,
        args.dpi,
    )


if __name__ == "__main__":
    main()
