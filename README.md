# Machine-Learning-Driven Optimization for Industrial Robot Control and Autonomous Motion Planning

Code, data and figures for the article

> Mannayee, G. and Grandhi, M. *Machine Learning-Driven Optimization for Industrial Robot Control and Autonomous Motion Planning Using Python.* Submitted to *Frontiers in Artificial Intelligence* (2026).

The study tests four places where machine learning can help an industrial robot, all in Python and all in simulation:

| Module | What is learned | Classical baseline | Robot model |
|---|---|---|---|
| Inverse kinematics | MLP (256-256-128) that gives a warm start to damped least squares | DLS from a home seed / 5 random restarts | UR5, standard DH |
| Tracking control | Residual torque (MLP 128-128 and ARD Gaussian process) added to computed-torque control | PID, computed-torque control (CTC) | 2-link vertical arm with payload and friction mismatch |
| Motion planning | Learned (k-NN kernel-density) sampler inside RRT* (LS-RRT*) | RRT, PRM, RRT* | 2-D configuration space with obstacles |
| Gain tuning | Bayesian optimisation (GP Matérn-5/2, expected improvement) | Random search, genetic algorithm | PID on the 2-link arm |

## Key results

All numbers are from the shipped raw results in `data/raw` and are reproduced by the scripts.

- **Inverse kinematics (500 test poses):** the hybrid MLP + DLS solver succeeded on 97.6 % of poses, against 85.4 % for home-seeded DLS. It needed a median of 4 iterations instead of 11, with a 95th-percentile solve time of 16.6 ms against 41.5 ms.
- **Residual dynamics:** on held-out data the MLP's RMSE was 0.233 / 0.170 N·m (joint 1 / joint 2, R² 0.998) and the GP's 0.401 / 0.300 N·m. The GP's 95 % intervals covered 93.6 % / 92.7 % of the samples.
- **Tracking (30 Monte-Carlo trials):**
  - Median RMSE: PID 36.4 mrad, CTC 54.4 mrad, CTC + MLP 4.9 mrad, CTC + GP 5.5 mrad (Friedman p = 3.9 × 10⁻¹⁹).
  - Both learned residuals beat both baselines in every trial (Cliff's δ = −1).
  - The MLP beat the GP in 29 of 30 trials.
- **Planning (60 problems with a verified solution):**
  - LS-RRT* found its first path sooner than RRT*: median 10.8 ms vs 15.1 ms (p = 0.018).
  - It reached a final cost of 0.977 × the oracle path length.
- **Gain tuning (10 seeds × 40 evaluations):** median final objective was 0.466 for Bayesian optimisation, 0.607 for random search and 0.734 for the genetic algorithm (Kruskal–Wallis p = 7.2 × 10⁻⁶).

> **Scope.** Every result comes from simulation on a two-core CPU. Timings depend on the machine and will differ on yours; accuracy, success rates and statistics do not, because every random draw is seeded.

## Repository layout

```
ml-robot-control-planning/
├── src/robotml/            Python package: models and algorithms
│   ├── ur5.py              UR5 DH kinematics, pose features, geometric Jacobian, DLS IK
│   ├── arm2link.py         2-link arm dynamics, friction, RK4 simulator, PID and CTC controllers
│   ├── planning.py         C-space environment, collision checking, RRT/RRT*/LS-RRT*, PRM
│   ├── stats.py            Cliff's delta, bootstrap CI, Holm correction
│   ├── plotstyle.py        Origin-style Matplotlib settings, 600-dpi JPEG export
│   └── config.py           Paths (ROBOTML_RAW, ROBOTML_BUILD)
├── scripts/                Experiment pipeline, run in numerical order
│   ├── 01_inverse_kinematics.py      → data/raw/ik_res.pkl
│   ├── 02_tracking_control.py        → resid.pkl, mc.pkl, grid.pkl
│   ├── 03_gain_tuning.py             → bo.pkl
│   ├── 04_motion_planning.py         → plan.pkl
│   ├── 05_statistics_and_tables.py   → stats.pkl, build/tables/*.csv
│   ├── 06_make_figures.py            → build/figures_final/Figure_01…20 + graphical abstract
│   ├── 07_export_datasheet.py        → data/ML_Robot_Datasheet.xlsx, data/csv/, references/
│   └── figures/step01…step12         figure scripts called by 06
├── data/
│   ├── ML_Robot_Datasheet.xlsx       complete data pack (33 sheets)
│   ├── csv/                          one CSV per sheet + full planning traces
│   └── raw/                          raw results (pickles) and reference metadata (JSON)
├── figures/                Figure_01 … Figure_20 and the graphical abstract (600 dpi JPEG)
├── tables/                 Table_01 … Table_16 (CSV) and Tables_1-16.docx
├── manuscript/             manuscript, cover letter, highlights, integrity audit (.docx); source/ = Markdown sources
├── references/             references.bib, references.csv, VERIFICATION.md (180 journal articles)
├── notebooks/              ML_robot_study_v2.ipynb: the original analysis record, cells in run order
├── docs/                   REPRODUCIBILITY.md, DATA_DICTIONARY.md
├── tests/                  pytest checks of the core models
├── run_all.py, Makefile    one-command pipeline
└── requirements.txt, environment.yml, CITATION.cff, LICENSE
```

## Installation

```bash
git clone https://github.com/<your-account>/ml-robot-control-planning.git
cd ml-robot-control-planning
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                              # 6 tests, < 2 s
```

Alternatively, with conda: `conda env create -f environment.yml && conda activate robotml`.

## Reproducing the results

| Command | What it does | Time (2-core CPU) |
|---|---|---|
| `python run_all.py --skip-experiments` | Rebuild statistics, tables, all 20 figures and the Excel datasheet from `data/raw` | ≈ 1 min |
| `python run_all.py` | Re-run every experiment, then everything above (overwrites `data/raw`) | ≈ 16–20 min |
| `ROBOTML_RAW=build/raw python run_all.py` | Full re-run into `build/raw`, leaving the shipped results untouched | ≈ 16–20 min |

`make figures`, `make all` and `make test` do the same. Regenerated figures from the shipped raw data are pixel-identical to those in `figures/`. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for seeds, versions and expected variation.

## Figures

| No. | File | Content |
|---|---|---|
| 1 | Figure_01_literature_landscape | The 180 cited works by topic and period |
| 2 | Figure_02_framework | Overall framework of the four ML modules |
| 3 | Figure_03_robot_configurations | UR5 and 2-link arm configurations |
| 4 | Figure_04_ik_learning | IK network learning curve and training history |
| 5 | Figure_05_ik_comparison | IK success, iterations and solve time by method |
| 6 | Figure_06_residual_parity | Residual-torque parity plots (MLP and GP) |
| 7 | Figure_07_gp_relevance_errors | GP ARD relevance and error distributions |
| 8 | Figure_08_tracking_timeseries | Joint tracking and torque time series, one trial |
| 9 | Figure_09_montecarlo_distributions | Tracking RMSE across 30 Monte-Carlo trials |
| 10 | Figure_10_effect_sizes | Pairwise Cliff's δ with bootstrap CIs |
| 11 | Figure_11_accuracy_energy | Accuracy versus mechanical energy |
| 12 | Figure_12_payload_sensitivity | RMSE versus payload |
| 13 | Figure_13_robustness_heatmap | Payload × speed robustness grid |
| 14 | Figure_14_planning_scene | Example planning scene and paths |
| 15 | Figure_15_planning_metrics | Planner success, cost and time |
| 16 | Figure_16_planning_paired | Paired first-path comparison, LS-RRT* vs RRT* |
| 17 | Figure_17_planning_convergence | Anytime cost convergence |
| 18 | Figure_18_bo_convergence | Gain-tuning convergence |
| 19 | Figure_19_latency_budget | Latency against real-time budgets |
| 20 | Figure_20_radar_summary | Summary radar of all modules |

## Data

`data/ML_Robot_Datasheet.xlsx` holds every number behind the tables and figures: per-pose IK results, held-out residual predictions, all Monte-Carlo trials and a full time series, the robustness grid, per-problem planning results, gain-tuning traces, the statistical tests, Tables 1–16, and the 180 references with their verification status. Each sheet is also in `data/csv/`. Columns and units are defined in [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md).

The raw pickles in `data/raw` hold Python dictionaries of NumPy arrays. They are loaded with `pickle.load` and the same package versions. Load pickles only from a source you trust.

## Citation

If you use this code or data, cite the article (details will be updated on publication) and this repository; see `CITATION.cff`.

## Licence

Code: MIT licence (`LICENSE`). Data, figures and tables: Creative Commons Attribution 4.0 (CC BY 4.0). The manuscript files in `manuscript/` are shared for review and remain under the authors' copyright until publication.

## Contact

Giriraj Mannayee, Vellore Institute of Technology (VIT), Vellore 632014, Tamil Nadu, India — m.giriraj@vit.ac.in
