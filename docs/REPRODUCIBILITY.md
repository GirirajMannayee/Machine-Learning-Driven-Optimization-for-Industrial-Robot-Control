# Reproducibility

## Software

Results in this repository were produced with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2, pandas 3.0.5 and openpyxl 3.1.5, on a two-core x86-64 Linux CPU with no GPU.

## Pipeline

| Step | Script | Inputs | Outputs |
|---|---|---|---|
| 1 | `01_inverse_kinematics.py` | — | `ik_res.pkl` |
| 2 | `02_tracking_control.py` | — | `resid.pkl`, `mc.pkl`, `grid.pkl` |
| 3 | `03_gain_tuning.py` | — | `bo.pkl` |
| 4 | `04_motion_planning.py` | — | `plan.pkl` |
| 5 | `05_statistics_and_tables.py` | pickles from steps 1–4 | `stats.pkl`, `build/tables/Table01…12*.csv` |
| 6 | `06_make_figures.py` | pickles, `build/tables`, reference JSON | `build/figures_final/Figure_01…20.jpg`, `Graphical_Abstract.jpg` |
| 7 | `07_export_datasheet.py` | pickles, `tables/` | `data/ML_Robot_Datasheet.xlsx`, `data/csv/`, `references/` |

Steps 1–4 are independent of one another. Paths are set in `src/robotml/config.py`:

- `ROBOTML_RAW` (default `data/raw`) is where raw results are written and read.
- `ROBOTML_BUILD` (default `build`) holds intermediate tables and figures.

`build/tables` uses the analysis' internal numbering (Table01 = manuscript Table 5, …, Table12 = manuscript Table 16). The renumbered tables are in `tables/`.

The figure scripts in `scripts/figures/` are the original figure cells, in the order in which they were run. Later steps redraw some figures in their final form, so run them all, in order (step 6 does this).

## Random seeds

| Experiment | Seeds |
|---|---|
| IK training poses / test poses | 7 / 11 |
| Monte-Carlo conditions / simulation noise | 101 / 55 |
| Residual excitation data / train–test split | 21 / 5 |
| Robustness grid | 77 |
| Gain tuning: random search / genetic algorithm / Bayesian optimisation / simulation | 1 / 2 / 3 / 5 |
| Planning: zones / learned-sampler library / problem seeds | 31 / 2026 / 909 |

## What reproduces exactly and what does not

- From the shipped raw data, `run_all.py --skip-experiments` regenerates figures that are pixel-identical to those in `figures/`, and the same tables and datasheet.
- A full re-run reproduces sample-based quantities (tracking RMSE, success rates, planning costs, statistics) to floating-point precision on the same library versions. The MLP and GP fits use seeded initialisation. Other BLAS builds or library versions can change the last digits.
- Wall-clock quantities depend on the machine and its load, and will differ: solve times, time to first path, controller step latency and training time. The planners stop on iteration counts, not on time, so their paths do not depend on speed.

## Verifying a re-run without overwriting the shipped data

```bash
ROBOTML_RAW=build/raw ROBOTML_BUILD=build/run python run_all.py
```

Copy `data/raw/*.json` (reference metadata) into `build/raw` first. Then compare `build/run/tables/*.csv` with `tables/`.

## Verification record (14 December 2026)

Scripts 01–05 were re-run from an empty raw folder on the same machine (total about 20 min) and their tables were compared with the shipped ones:

- **Identical:** Tables 5–8 and 11–15, i.e. settings, parameters, Monte-Carlo tracking, statistics, robustness grid and gain optimisation.
- **Unchanged values:** every success rate, error, RMSE, R², coverage, path-cost ratio and collision-check count in Tables 9, 10, 14 and 16.
- **Timing columns only differed:** for example LS-RRT* median time to first path was 11.2 ms in the re-run and 10.8 ms in the shipped run; RRT* was 17.7 ms and 15.1 ms.

`run_all.py --skip-experiments` on the shipped raw data reproduced all 20 figures pixel-for-pixel.
