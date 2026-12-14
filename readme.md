# EncodingNeuronalShape
Code for the article *Encoding neuronal shape in the stochastic dynamics of branching processes.*
Tools for neuronal tree analysis and simulation, organized as two Python packages:

- `DendroTree`: graph/tree utilities and morphology metrics
- `SimulationTree`: Simulation code for the growth of 2D sensory neurons

`DataAnalysis` contains the data and code used for statistical tests.

- [Installation](#installation)
- [Run Simulations of dendritic morphogenesis](#run-simulations-of-dendritic-morphogenesis): code for running the simulations of dendritic morphogenesis.
- [DataAnalysis](#dataanalysis): data and code used for statistical tests.

## Installation

### Requirements

- Linux or WSL on Windows is recommended
- Python 3.10+ 
- `ffmpeg` for MP4 animation export: <https://ffmpeg.org/download.html>

### Installed dependencies (`neuronal` environment)

The following inventory records all packages and exact versions reported by
`conda list -n neuronal` on 2026-12-14 (Linux, Python 3.12.13), including
transitive dependencies, runtime libraries, and installed project packages.
Packages marked `pip` are reported by Conda as pip-installed.

| Package | Version | Installed with |
| --- | --- | --- |
| `_libgcc_mutex` | `0.1` | Conda |
| `_openmp_mutex` | `5.1` | Conda |
| `bzip2` | `1.0.8` | Conda |
| `ca-certificates` | `2026.5.14` | Conda |
| `contourpy` | `1.3.3` | pip |
| `cycler` | `0.12.1` | pip |
| `dendrogenesis` | `0.1.0` | pip |
| `dendrotree` | `0.1.0` | pip |
| `et-xmlfile` | `2.0.0` | pip |
| `fonttools` | `4.63.0` | pip |
| `imageio` | `2.37.3` | pip |
| `jinja2` | `3.1.6` | pip |
| `kiwisolver` | `1.5.0` | pip |
| `lazy-loader` | `0.5` | pip |
| `ld_impl_linux-64` | `2.44` | Conda |
| `libexpat` | `2.8.0` | Conda |
| `libffi` | `3.4.8` | Conda |
| `libgcc` | `15.2.0` | Conda |
| `libgcc-ng` | `15.2.0` | Conda |
| `libstdcxx` | `15.2.0` | Conda |
| `libuuid` | `1.41.5` | Conda |
| `libxcb` | `1.17.0` | Conda |
| `libzlib` | `1.3.1` | Conda |
| `llvmlite` | `0.47.0` | pip |
| `markupsafe` | `3.0.3` | pip |
| `matplotlib` | `3.10.9` | pip |
| `ncurses` | `6.5` | Conda |
| `networkx` | `3.6.1` | pip |
| `numba` | `0.65.1` | pip |
| `numpy` | `2.4.6` | pip |
| `openpyxl` | `3.1.5` | pip |
| `openssl` | `3.5.6` | Conda |
| `packaging` | `26.0` | Conda |
| `pandas` | `3.0.3` | pip |
| `patsy` | `1.0.2` | pip |
| `piecewise-regression` | `1.5.0` | pip |
| `pillow` | `12.2.0` | pip |
| `pip` | `26.0.1` | Conda |
| `pthread-stubs` | `0.3` | Conda |
| `pyparsing` | `3.3.2` | pip |
| `python` | `3.12.13` | Conda |
| `python-dateutil` | `2.9.0.post0` | pip |
| `readline` | `8.3` | Conda |
| `rustworkx` | `0.17.1` | pip |
| `scikit-image` | `0.26.0` | pip |
| `scipy` | `1.17.1` | pip |
| `seaborn` | `0.13.2` | pip |
| `setuptools` | `82.0.1` | Conda |
| `simulation-tree` | `0.1.0` | pip |
| `six` | `1.17.0` | pip |
| `skan` | `0.13.1` | pip |
| `sqlite` | `3.51.2` | Conda |
| `statannotations` | `0.7.2` | pip |
| `statsmodels` | `0.14.6` | pip |
| `tifffile` | `2026.5.15` | pip |
| `tk` | `8.6.15` | Conda |
| `toolz` | `1.1.0` | pip |
| `tqdm` | `4.67.3` | pip |
| `tzdata` | `2026a` | Conda |
| `wheel` | `0.46.3` | Conda |
| `xorg-libx11` | `1.8.12` | Conda |
| `xorg-libxau` | `1.0.12` | Conda |
| `xorg-libxdmcp` | `1.1.5` | Conda |
| `xorg-xorgproto` | `2024.1` | Conda |
| `xz` | `5.8.2` | Conda |
| `zlib` | `1.3.1` | Conda |

`ffmpeg` is an external requirement for MP4 export and is not included in this environment inventory.

### Setup

Typical installation time: approximately **1 hour**.

Clone the repository, then create and activate an environment:

```bash
conda create -n neuronal_shape python=3.12
conda activate neuronal_shape
```

Go to the repository and install in this order:

```bash
pip install ./DendroTree
pip install ./SimulationTree
pip install ./DataAnalysis
```

## Run Simulations of dendritic morphogenesis
This step is optional for running the DataAnalysis part which contains cached version of the data in the "raw_data" subfolders.

Go to the simulation package directory:

```bash
cd SimulationTree
```

Run one of the provided scripts:

- Three models from the article:

```bash
MPLBACKEND=Agg python run_simulations/script_launch_simu_3_models.py
```

- Parameter variation for anomalous diffusion (`lambda`, `kappa`, `sigma`, `alpha`):

```bash
MPLBACKEND=Agg python run_simulations/script_launch_parameters_variation.py
```

- Exploration of front-speed scaling vs. anomalous diffusion parameters:

```bash
MPLBACKEND=Agg python run_simulations/script_launch_simu_exploration.py
```

Outputs are written to directories whose names start with `simulation_result`.

## DataAnalysis

This part contains 9 scripts:
### 1. Morphometrics analysis
Plot morphometrics of class I and class IV neurons.
Results: [DataAnalysis/Result/1_morphometrics](DataAnalysis/Result/1_morphometrics)

### 2. Branching rate analysis
Estimate branching rate trends and compare class I, class IV, and class IV MT-inhibited conditions.
Results: [DataAnalysis/Result/2_branching_rate](DataAnalysis/Result/2_branching_rate)

### 3. Post-contact analysis
Measure post-contact branch behavior (memory time and displacement) and compare classes.
Results: [DataAnalysis/Result/3_post_contact](DataAnalysis/Result/3_post_contact)

### 4. Front speed and switching analysis
Analyze growth/retraction switching, drift, and diffusion from high-frame-rate trajectories, as well as the dependence between phase speed and duration.
Results: [DataAnalysis/Result/4_von_voff_ton_toff_slope_duration](DataAnalysis/Result/4_von_voff_ton_toff_slope_duration)

### 5. Increment statistics (`alpha`, `sigma`, `mu`)
Estimate increment-model parameters per class and test class differences.
Results: [DataAnalysis/Result/5_increments_alpha_sigma_mu](DataAnalysis/Result/5_increments_alpha_sigma_mu)

### 6. Simulation morphometrics
Compute morphometrics on simulated trees and plot comparison with experimental data for each of the three models of the article.
Results: [DataAnalysis/Result/6_simulation_morphometrics](DataAnalysis/Result/6_simulation_morphometrics)

### 7. Parameter variation analysis
Quantify how morphometrics on simulated trees change when model parameters are varied.
Results: [DataAnalysis/Result/7_parameter_variation](DataAnalysis/Result/7_parameter_variation)

### 8. Tubulin MT-only invasion
Measure microtubule invasion speed in class I vs class IV.
Results: [DataAnalysis/Result/8_tubulin_mt_only_invasion](DataAnalysis/Result/8_tubulin_mt_only_invasion)

### 9. SI front propagation
Generate supplementary front-propagation figures.
Results: [DataAnalysis/Result/9_SI_front_propagation](DataAnalysis/Result/9_SI_front_propagation)
