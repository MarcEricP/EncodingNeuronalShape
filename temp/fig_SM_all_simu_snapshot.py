
        # === per-movie comparison: Real + 3 models ===
import os
# os.environ.setdefault("MPLBACKEND", "Agg")
# import matplotlib
# matplotlib.use("Agg")
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# project_style.set_style()
import project_style
import matplotlib
import os
import json
import numpy as np
from skimage import io
import matplotlib.pyplot as plt
import seaborn
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import tqdm

from dendrotree.nx_graph import nx_graph, metrics
from dendrotree.tree_structure import swc_rx, tree_operations, tree_plot, mask_rx
from dendrogenesis import useful_plt, useful_stats

basic_figsize = (8, 6)
  # for figures that used 'all' originally


def make_figsize(nrows, ncols):
    return (1.6*basic_figsize[0] , 1.8*basic_figsize[1] * nrows/ncols)


    
if __name__ == "__main__":  

    # toggles/params
    PALAVALLI_SEPARATE_SCALE = True   # True: Palavalli row has its own scale per column; False: share with real row
    SCALEBAR_LENGTH_UM = 10.0        # scalebar length in microns, drawn on every subplot

    def _plot_rx(ax, rx_tree):
        ax = tree_plot.plot_position(rx_tree, ax, "position", cmap="black")
        ax.autoscale()
        ax._no_scalebar = False
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(bottom=False, left=False)

    def _plot_swc_if_exists(ax, swc_file):
        if not os.path.exists(swc_file):
            ax._no_scalebar = True
            ax.text(0.5, 0.5, "N/A", transform=ax.transAxes, ha="center", va="center", fontsize=18)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_xticks([])
            ax.set_yticks([])
            return False
        with open(swc_file, "r") as f:
            swc_str = f.read()
        simu_rx = swc_rx.swc2rx(swc_str)
        graph_root = tree_operations.find_root(simu_rx)
        root_x, root_y = simu_rx[graph_root]["position"][0], simu_rx[graph_root]["position"][1]
        for node in simu_rx.node_indices():
            simu_rx[node]["position"] = -1j * (
                (simu_rx[node]["position"][0] - root_x)
                + 1j * (simu_rx[node]["position"][1] - root_y)
            )
        _plot_rx(ax, simu_rx)
        return True

    # scale bar on the first cell (real row, col 0)
    def add_scalebar(ax, length_um=SCALEBAR_LENGTH_UM):
        if getattr(ax, "_no_scalebar", False):
            return
        dx = abs(ax.get_xlim()[1] - ax.get_xlim()[0])
        f = length_um / dx if dx else 0.1
        ax.plot([1-0.02-f, 1-0.02], [0.06, 0.06],
                transform=ax.transAxes, lw=6, solid_capstyle='butt', clip_on=False, c="black")
        ax.text(1-0.02-f/2, 0.09, fr"{length_um:g} $\mu m$",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=30)
    
    pixels_per_microns = 16

    frame_to_plot = [0, 100, 200, 299]
    frame_time_AEL = ["16h", "17h40", "19h20", "21h"]

    frame_to_plot = [0, 150, 299]
    frame_time_AEL = ["16h", "18h30","21h"]

    base_dir_data = "/mnt/c/Users/menir/Documents/0000NeuronsData/clean_movies_1_min"

    # === choose the simus to include ===
    simu_names = [
        "GENNORM_IID", "ARFIMA", "GENNORM_IID_zero_drift",
        "ARFIMA_zero_drift", "PALAVALLI", "PALAVALLI_zero_drift"
    ]
    root_figure_dir = os.path.join(os.getcwd(), "000_figures_main_article_final/fig_SM_all_simu_snapshot")
    real_cache_path = os.path.join(os.getcwd(),"000_figures_main_article_final/fig_SM_all_simu_metrics", "save_compute_REAL.json")
    with open(real_cache_path, "r") as f:
        dict_real_only = json.load(f)

    def simu_path_for(simu_name, n_class, movie_name, with_branch_dep):
        # base_dir_simu = f"/home/menir/simulation_tree/simulation_result/{simu_name}"
        base_dir_simu = f"/home/menir/simulation_tree/simulation_result_no_branch_dep_kappa_mt_inh/{simu_name}"
        if with_branch_dep:
            return os.path.join(base_dir_simu, n_class, movie_name + "_branch_dep", "0", "swc")
        else:
            return os.path.join(base_dir_simu, n_class, movie_name, "1", "swc")

    # rows order and labels depend (row 3) on the class
    for n_class, with_branch_dep, basic_figsize in zip(
        ["class_I", "class_IV","class_IV_MT_inh"],
        [False, False,False],                # keep your original per-class branch_dep choice
        [(6, 6), (6, 6),(6,6)]
    ):
        if n_class not in dict_real_only or "real" not in dict_real_only[n_class]:
            continue
        #break
        all_movies = list(dict_real_only[n_class]["real"].keys())

        for movie_name in all_movies:
            nrows = 5
            ncols = len(frame_to_plot)

            fig = plt.figure(figsize=(basic_figsize[0]*ncols, basic_figsize[1]*nrows), layout="constrained")
            fig.set_constrained_layout_pads(w_pad=0.01, h_pad=0.01, wspace=0.0, hspace=0.06)
            axs = fig.subplots(nrows=nrows, ncols=ncols, sharex=False, sharey=False)

            # Share axes: default is all rows share the real-row scale;
            # when requested, the Palavalli row gets its own scale shared across its columns.
            ref_main = axs[0, 0]
            ref_pal = axs[1, 0] if PALAVALLI_SEPARATE_SCALE else ref_main

            for c in range(1, ncols):
                axs[0, c].sharex(ref_main)
                axs[0, c].sharey(ref_main)

            for r in range(1, nrows):
                row_ref = ref_pal if (r == 1 and PALAVALLI_SEPARATE_SCALE) else ref_main
                for c in range(ncols):
                    if axs[r, c] is not row_ref:
                        axs[r, c].sharex(row_ref)
                        axs[r, c].sharey(row_ref)

            # determine sim names for rows 2–5
            row2_simu = "PALAVALLI_zero_drift" if n_class != "class_IV_MT_inh" else None
            # row3 = correct scale diffusive (zero drift), row4 = subdiffusive, row5 = with drift
            row3_simu = "GENNORM_IID_zero_drift"
            row4_simu = "ARFIMA_zero_drift"
            row5_simu = "GENNORM_IID"

            # paths
            movie_path = os.path.join(base_dir_data, n_class, movie_name, "ij_sift", "neuron_structure.tif")
            simu2_path = simu_path_for(row2_simu, n_class, movie_name, with_branch_dep) if row2_simu is not None else None
            simu3_path = simu_path_for(row3_simu, n_class, movie_name, with_branch_dep)
            simu4_path = simu_path_for(row4_simu, n_class, movie_name, with_branch_dep) if row4_simu is not None else None
            simu5_path = simu_path_for(row5_simu, n_class, movie_name, with_branch_dep) if row5_simu is not None else None

            movie = io.imread(movie_path)

            # helper to plot an rx tree into a target ax


            for k, (t, t_ael) in tqdm.tqdm(enumerate(zip(frame_to_plot, frame_time_AEL)), total=len(frame_to_plot)):
                # ----- real row (row 0)
                movie_g = nx_graph.mask2nx(movie[t], has_root=True, has_contact=True)
                movie_g = nx_graph.refine_graph(movie_g, max_l=8)
                movie_rx = mask_rx.nx2rx(movie_g, nx_graph.get_root(movie_g))

                # recenter + pixel->µm scaling
                graph_root = tree_operations.find_root(movie_rx)
                root_pos = movie_rx[graph_root]["position"]
                for node in movie_rx.node_indices():
                    movie_rx[node]["position"] = -1j*(movie_rx[node]["position"] - root_pos)/pixels_per_microns
                _plot_rx(axs[0, k], movie_rx)

                # title on top row
                axs[0, k].set_title(f"{t_ael} AEL", fontsize=30)

                # ----- row 1: PALAVALLI_zero_drift
                if simu2_path is None:
                    axs[1, k]._no_scalebar = True
                    axs[1, k].text(0.5, 0.5, "N/A", transform=axs[1, k].transAxes, ha="center", va="center", fontsize=18)
                    for s in axs[1, k].spines.values():
                        s.set_visible(False)
                    axs[1, k].set_xticks([])
                    axs[1, k].set_yticks([])
                else:
                    _plot_swc_if_exists(axs[1, k], os.path.join(simu2_path, f"{t}.swc"))

                # ----- row 2: GENNORM variant
                _plot_swc_if_exists(axs[2, k], os.path.join(simu3_path, f"{t}.swc"))

                # ----- row 3: ARFIMA_zero_drift (subdiffusive)
                if simu4_path is None:
                    axs[3, k]._no_scalebar = True
                    axs[3, k].text(0.5, 0.5, "N/A", transform=axs[3, k].transAxes, ha="center", va="center", fontsize=18)
                    for s in axs[3, k].spines.values():
                        s.set_visible(False)
                    axs[3, k].set_xticks([])
                    axs[3, k].set_yticks([])
                else:
                    _plot_swc_if_exists(axs[3, k], os.path.join(simu4_path, f"{t}.swc"))

                # ----- row 4: GENNORM_IID (correct scale diffusive with drift)
                if simu5_path is None:
                    axs[4, k]._no_scalebar = True
                    axs[4, k].text(0.5, 0.5, "N/A", transform=axs[4, k].transAxes, ha="center", va="center", fontsize=18)
                    for s in axs[4, k].spines.values():
                        s.set_visible(False)
                    axs[4, k].set_xticks([])
                    axs[4, k].set_yticks([])
                else:
                    _plot_swc_if_exists(axs[4, k], os.path.join(simu5_path, f"{t}.swc"))

            # row labels
            axs[0, 0].set_ylabel("Experiment", fontsize=30)
            axs[1, 0].set_ylabel("2-state Markov", fontsize=30)
            axs[2, 0].set_ylabel("Correct scale diffusive", fontsize=30)
            axs[3, 0].set_ylabel("Subdiffusive", fontsize=30)
            axs[4, 0].set_ylabel("Correct scale diffusive with drift", fontsize=30)



            for r in range(nrows):
                for c in range(ncols):
                    add_scalebar(axs[r, c])

            # adjust figure size/aspect from reference axes
            def _square_limits(ax):
                x0, x1 = ax.get_xlim()
                y0, y1 = ax.get_ylim()
                cx, cy = 0.5*(x0+x1), 0.5*(y0+y1)
                span = max(x1 - x0, y1 - y0, 1e-9)
                half = 0.5*span
                ax.set_xlim(cx - half, cx + half)
                ax.set_ylim(cy - half, cy + half)

            _square_limits(ref_main)
            if PALAVALLI_SEPARATE_SCALE:
                _square_limits(ref_pal)

            dx = abs(ref_main.get_xlim()[1] - ref_main.get_xlim()[0])
            dy = abs(ref_main.get_ylim()[1] - ref_main.get_ylim()[0])
            ratio = (dx / dy) if dy else 1.0
            cell_h = basic_figsize[1]
            cell_w = cell_h * ratio
            fig.set_size_inches(cell_w * ncols, cell_h * nrows, forward=True)
            for r in range(nrows):
                for c in range(ncols):
                    axs[r, c].set_box_aspect(1.0)

            # build sanitized filename (no underscores)
            base_name = f"timelapse-{n_class}-{movie_name}{'-branch-dep' if with_branch_dep else ''}"
            base_name = base_name.replace("_", "-")

            outdir = os.path.join(root_figure_dir, "compare_per_movie", n_class, movie_name)
            os.makedirs(outdir, exist_ok=True)
            for extension in ("png", "pdf", "svg"):
                out_p = os.path.join(outdir, f"{base_name}.{extension}")
                print("saved", out_p)
                plt.savefig(out_p, bbox_inches="tight", pad_inches=0.02,dpi=500)
            plt.close()

    # === special panel for requested movies ===
    special_movies = [
        ("class_I", "24.12.10 221 overnight 1 min_1", "Class-I"),
        ("class_IV", "MAX_24-03-02--ppkIII_ddaC_e3_A4_1min_10h_t1", "Class-IV"),
    ]
    if "class_IV_MT_inh" in dict_real_only and dict_real_only["class_IV_MT_inh"]["real"]:
        mt_movies = sorted(dict_real_only["class_IV_MT_inh"]["real"].keys())
        special_movies.append(("class_IV_MT_inh", mt_movies[0], "Class-IV MT inh"))
    else:
        print("[warning] No real movie found for class_IV_MT_inh; MT-inh row not added.")
    t_last = 299  # use last frame

    nrows, ncols = len(special_movies), 4
    fig = plt.figure(figsize=(basic_figsize[0]*ncols, basic_figsize[1]*nrows), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.01, h_pad=0.01, wspace=0.0, hspace=0.06)
    axs = fig.subplots(nrows=nrows, ncols=ncols, sharex=False, sharey=False)

    # column titles on top row
    col_titles = ["Experiment", "2-state model", "Correct scale diffusive model", "Subdiffusive model"]
    for c, title in enumerate(col_titles):
        axs[0, c].set_title(title, fontsize=24)

    # share axes: Palavalli column (col 1) together where available; all other columns together
    main_group = [axs[r, c] for r in range(nrows) for c in (0, 2, 3)]
    pal_group = [axs[r, 1] for r, (n_class, _, _) in enumerate(special_movies) if n_class != "class_IV_MT_inh"]
    main_ref = main_group[0]
    pal_ref = pal_group[0] if pal_group else None
    # matplotlib stores shared axes groupers under _shared_axes["x"] / ["y"]
    main_ref._shared_axes["x"].join(main_ref, *main_group[1:])
    main_ref._shared_axes["y"].join(main_ref, *main_group[1:])
    if pal_ref is not None and len(pal_group) > 1:
        pal_ref._shared_axes["x"].join(pal_ref, *pal_group[1:])
        pal_ref._shared_axes["y"].join(pal_ref, *pal_group[1:])

    for r, (n_class, movie_name, row_label) in enumerate(special_movies):
        with_branch_dep = False

        # choose models per class (same mapping as main grid)
        pal_simu = "PALAVALLI_zero_drift" if n_class != "class_IV_MT_inh" else None
        diff_simu = "GENNORM_IID_zero_drift"
        subdiff_simu = "ARFIMA_zero_drift"

        movie_path = os.path.join(base_dir_data, n_class, movie_name, "ij_sift", "neuron_structure.tif")
        pal_path = simu_path_for(pal_simu, n_class, movie_name, with_branch_dep) if pal_simu is not None else None
        diff_path = simu_path_for(diff_simu, n_class, movie_name, with_branch_dep)
        subdiff_path = simu_path_for(subdiff_simu, n_class, movie_name, with_branch_dep)

        movie = io.imread(movie_path)

        # col 0: real last frame
        movie_g = nx_graph.mask2nx(movie[t_last], has_root=True, has_contact=True)
        movie_g = nx_graph.refine_graph(movie_g, max_l=8)
        movie_rx = mask_rx.nx2rx(movie_g, nx_graph.get_root(movie_g))
        graph_root = tree_operations.find_root(movie_rx)
        root_pos = movie_rx[graph_root]["position"]
        for node in movie_rx.node_indices():
            movie_rx[node]["position"] = -1j*(movie_rx[node]["position"] - root_pos)/pixels_per_microns
        _plot_rx(axs[r, 0], movie_rx)

        # col 1: Palavalli (not available for class_IV_MT_inh)
        if pal_path is not None:
            ok = _plot_swc_if_exists(axs[r, 1], os.path.join(pal_path, f"{t_last}.swc"))
            if not ok:
                pass
        else:
            axs[r, 1]._no_scalebar = True
            axs[r, 1].text(0.5, 0.5, "N/A", transform=axs[r, 1].transAxes, ha="center", va="center", fontsize=18)
            for s in axs[r, 1].spines.values():
                s.set_visible(False)
            axs[r, 1].set_xticks([])
            axs[r, 1].set_yticks([])

        # col 2: diffusive model
        _plot_swc_if_exists(axs[r, 2], os.path.join(diff_path, f"{t_last}.swc"))

        # col 3: subdiffusive model
        _plot_swc_if_exists(axs[r, 3], os.path.join(subdiff_path, f"{t_last}.swc"))

        axs[r, 0].set_ylabel(row_label, fontsize=24)

    # scalebars on all subplots
    for r in range(nrows):
        for c in range(ncols):
            add_scalebar(axs[r, c])

    # harmonize scales separately for main group (cols 0,2,3) and Palavalli group (col 1)
    def _square_group(group):
        xs = [ax.get_xlim() for ax in group]
        ys = [ax.get_ylim() for ax in group]
        x0, x1 = min(x[0] for x in xs), max(x[1] for x in xs)
        y0, y1 = min(y[0] for y in ys), max(y[1] for y in ys)
        cx, cy = 0.5*(x0+x1), 0.5*(y0+y1)
        span = max(x1 - x0, y1 - y0, 1e-9)
        half = 0.5*span
        for ax in group:
            ax.set_xlim(cx - half, cx + half)
            ax.set_ylim(cy - half, cy + half)
            ax.set_box_aspect(1.0)
        return span

    main_group = [axs[r, c] for r in range(nrows) for c in (0, 2, 3)]
    pal_group = [axs[r, 1] for r, (n_class, _, _) in enumerate(special_movies) if n_class != "class_IV_MT_inh"]

    main_span = _square_group(main_group)
    if pal_group:
        _square_group(pal_group)

    dx = main_span
    dy = main_span
    ratio = (dx / dy) if dy else 1.0
    cell_h = basic_figsize[1]
    cell_w = cell_h * ratio
    fig.set_size_inches(cell_w * ncols, cell_h * nrows, forward=True)

    outdir = os.path.join(root_figure_dir, "special_panels")
    os.makedirs(outdir, exist_ok=True)
    base_name = "timelapse-class-I-and-IV-special"
    for extension in ("png", "pdf", "svg"):
        out_p = os.path.join(outdir, f"{base_name}.{extension}")
        print("saved", out_p)
        plt.savefig(out_p, bbox_inches="tight", pad_inches=0.02,dpi=500)
    plt.close()
