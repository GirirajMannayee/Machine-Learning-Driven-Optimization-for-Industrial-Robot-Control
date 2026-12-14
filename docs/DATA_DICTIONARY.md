# Data dictionary

Every sheet of `data/ML_Robot_Datasheet.xlsx` is also `data/csv/<sheet>.csv`. Units are in the column names: mm, mrad, rad, deg, N·m (Nm), J, ms, s, kg. Scale factors (friction_scale, speed_scale) are dimensionless multipliers of the nominal value. All data are simulation outputs.

## IK_learning_curve

Direct-MLP IK accuracy versus training-set size (2.5k–60k poses).

6 rows. Columns: `training_poses`, `median_position_error_mm`, `mean_position_error_mm`, `p90_position_error_mm`, `training_time_s`, `epochs`

## IK_training_history

Per-epoch training loss and validation R² of the 60k-pose IK network.

73 rows. Columns: `epoch`, `training_loss`, `validation_R2`

## IK_per_pose

Each of 500 test poses × 4 IK methods. success = position error < 0.1 mm and orientation error < 1e-3 rad within 150 DLS iterations.

2000 rows. Columns: `pose_id`, `method`, `position_error_mm`, `orientation_error_deg`, `dls_iterations`, `success`, `solve_time_ms`

## Residual_heldout

2000 held-out samples: measured residual torque (true plant minus nominal CTC model) and MLP / GP predictions with GP standard deviation.

2000 rows. Columns: `sample_id`, `measured_residual_j1_Nm`, `measured_residual_j2_Nm`, `MLP_pred_j1_Nm`, `MLP_pred_j2_Nm`, `GP_mean_j1_Nm`, `GP_mean_j2_Nm`, `GP_sd_j1_Nm`, `GP_sd_j2_Nm`

## GP_ARD_lengthscales

Fitted ARD length-scales of the two GP residual models; relevance = 1 / length-scale (inputs standardised).

6 rows. Columns: `input`, `lengthscale_GP_joint1`, `lengthscale_GP_joint2`, `relevance_GP_joint1`, `relevance_GP_joint2`

## Tracking_MC_trials

30 Monte-Carlo trials × 4 controllers. RMSE and peak error over t = 1–10 s; energy = ∫|τ·q̇| dt over t = 1–10 s.

120 rows. Columns: `trial_id`, `controller`, `payload_kg`, `friction_scale`, `speed_scale`, `rmse_mrad`, `peak_error_mrad`, `mechanical_energy_J`, `rms_torque_Nm`

## Tracking_timeseries_trial

Full 1-kHz-sampled (logged every 10 ms) time series of the median-payload trial for all controllers.

1000 rows. Columns: `time_s`, `q1_ref_rad`, `q2_ref_rad`, `PID_q1_rad`, `PID_q2_rad`, `PID_error_norm_mrad`, `PID_tau1_Nm`, `PID_tau2_Nm`, `CTC_q1_rad`, `CTC_q2_rad`, `CTC_error_norm_mrad`, `CTC_tau1_Nm`, `CTC_tau2_Nm`, `CTC_MLP_residual_q1_rad`, `CTC_MLP_residual_q2_rad`, `CTC_MLP_residual_error_norm_mrad`, `CTC_MLP_residual_tau1_Nm`, `CTC_MLP_residual_tau2_Nm`, `CTC_GP_residual_q1_rad`, `CTC_GP_residual_q2_rad`, `CTC_GP_residual_error_norm_mrad`, `CTC_GP_residual_tau1_Nm`, `CTC_GP_residual_tau2_Nm`

## Controller_step_time

Median wall-clock time of one control step (batch of 30 arms), ms.

4 rows. Columns: `controller`, `median_step_time_ms`

## Robustness_grid

RMSE and energy on the 7 payload × 5 speed grid for each controller.

140 rows. Columns: `controller`, `payload_kg`, `speed_scale`, `rmse_mrad`, `mechanical_energy_J`

## Planning_problems

60 feasible problems × 4 planners. length_over_oracle = path length / 2000-node PRM oracle length; inf/blank when no path.

240 rows. Columns: `problem_id`, `planner`, `success`, `path_length_rad`, `oracle_length_rad`, `length_over_oracle`, `time_to_first_path_ms`, `total_time_ms`, `collision_checks`, `tree_or_roadmap_nodes`, `iterations_to_first_path`

## Planning_anytime_summary

Fraction solved and median (IQR) best length / oracle at selected iterations for RRT* and LS-RRT*. Full per-iteration traces: data/csv/Planning_anytime_traces.csv.

30 rows. Columns: `planner`, `iteration`, `fraction_solved`, `median_length_over_oracle`, `q1_length_over_oracle`, `q3_length_over_oracle`

## Gain_tuning_traces

Objective J = RMSE/RMSE0 + 0.3·E/E0 for every evaluation (10 seeds × 40 evaluations × 3 optimisers); best_so_far_J is the running minimum.

1200 rows. Columns: `optimizer`, `seed`, `evaluation`, `objective_J`, `best_so_far_J`

## Gain_tuning_best

Best PID gains found by Bayesian optimisation and the log-uniform search bounds.

6 rows. Columns: `parameter`, `best_BO_gain`, `lower_bound`, `upper_bound`

## Statistics_pairwise

Wilcoxon signed-rank tests on tracking RMSE with Holm correction and Cliff's δ with 95 % bootstrap CI (lo, hi).

6 rows. Columns: `Comparison`, `Median_paired_diff_mrad`, `Wilcoxon_W`, `p_raw`, `Cliffs_delta`, `CI`, `d`, `lo`, `hi`, `p_Holm`

## Statistics_omnibus

Friedman test over the four controllers.

1 rows. Columns: `test`, `statistic`, `p_value`

## Table_01_literature_inverse_kin

Manuscript Table 1 as printed in the article.

9 rows. Columns: `Study`, `Method`, `Robot / application`, `Role of learning`, `Shared element with this study`, `Difference in this study`

## Table_02_literature_residual_dy

Manuscript Table 2 as printed in the article.

8 rows. Columns: `Study`, `Method`, `Robot / application`, `Role of learning`, `Shared element with this study`, `Difference in this study`

## Table_03_literature_learned_sam

Manuscript Table 3 as printed in the article.

8 rows. Columns: `Study`, `Method`, `Robot / application`, `Role of learning or heuristic`, `Shared element with this study`, `Difference in this study`

## Table_04_literature_controller_

Manuscript Table 4 as printed in the article.

8 rows. Columns: `Study`, `Method`, `Controller / application`, `Search strategy`, `Shared element with this study`, `Difference in this study`

## Table_05_simulation_settings

Manuscript Table 5 as printed in the article.

6 rows. Columns: `Item`, `Setting`, `Scope`, `Value 1`, `Value 2`, `Remarks`

## Table_06_UR5_DH

Manuscript Table 6 as printed in the article.

6 rows. Columns: `Joint i`, `θi (rad)`, `di (m)`, `ai (m)`, `αi (rad)`, `Sampled range (rad)`

## Table_07_arm_parameters

Manuscript Table 7 as printed in the article.

6 rows. Columns: `Element`, `Parameter`, `Value`, `Parameter `, `Value `, `Remarks`

## Table_08_ml_hyperparameters

Manuscript Table 8 as printed in the article.

6 rows. Columns: `Model`, `Input → output`, `Architecture / kernel`, `Training / acquisition`, `Data budget`, `Remarks`

## Table_09_ik_results

Manuscript Table 9 as printed in the article.

4 rows. Columns: `Method`, `Success rate (%)`, `Median position error (mm)`, `95th-pct position error (mm)`, `Mean DLS iterations`, `Solve time median / P95 (ms)`

## Table_10_residual_models

Manuscript Table 10 as printed in the article.

2 rows. Columns: `Model`, `RMSE joint 1 (N·m)`, `RMSE joint 2 (N·m)`, `R² joint 1 / 2`, `Training time (s)`, `95 % interval coverage, joint 1 / 2 (%)`

## Table_11_tracking_montecarlo

Manuscript Table 11 as printed in the article.

4 rows. Columns: `Controller`, `RMSE_mrad`, `Max_error_mrad`, `Mechanical_energy_J`, `RMS_torque_Nm`, `RMSE_reduction_vs_CTC_pct`

## Table_12_statistics

Manuscript Table 12 as printed in the article.

6 rows. Columns: `Comparison`, `Median_paired_diff_mrad`, `Wilcoxon_W`, `p_Holm`, `Cliffs_delta`, `CI`

## Table_13_robustness_grid

Manuscript Table 13 as printed in the article.

4 rows. Columns: `Controller`, `Mean_RMSE_mrad`, `Worst_RMSE_mrad`, `Worst_case_condition`, `RMSE_at_trained_payload_mrad`, `Spread_max_over_min`

## Table_14_planning

Manuscript Table 14 as printed in the article.

4 rows. Columns: `Planner`, `Success_pct`, `Cost_over_oracle`, `Time_to_first_ms`, `Total_time_ms`, `Collision_checks`

## Table_15_gain_optimisation

Manuscript Table 15 as printed in the article.

3 rows. Columns: `Optimiser`, `Final best J, median [IQR]`, `Best J over seeds`, `Seeds reaching J ≤ 0.6`, `Median evaluations to J ≤ 0.6`, `Mann–Whitney p vs BO`

## Table_16_computation

Manuscript Table 16 as printed in the article.

6 rows. Columns: `Module`, `Operation`, `Median latency (ms)`, `Real-time budget`, `Budget used (%)`, `Offline training (s)`

## References

The 180 cited journal articles with full bibliographic fields, DOI and Crossref re-verification status.

180 rows. Columns: `in_text_citation`, `authors`, `year`, `title`, `journal`, `volume`, `issue`, `pages_or_article`, `doi`, `doi_url`, `crossref_reverification`

## data/raw

| File | Contents |
|---|---|
| ik_res.pkl | IK learning curve, training history, per-pose results of the four methods |
| resid.pkl | Held-out residual targets and MLP/GP predictions, accuracy summary, fitted GP kernels |
| mc.pkl | Monte-Carlo conditions and full simulation records for the four controllers |
| grid.pkl | Payload × speed robustness grid |
| plan.pkl | Per-problem planner results, anytime histories, oracle costs, scenes |
| bo.pkl | Gain-tuning objective traces and best gains |
| stats.pkl | Statistical test tables |
| biblio.json | Bibliographic records of the 180 references (Crossref) |
| ref_reverify.json | Independent DOI re-verification of each reference |
| ref_groups.json, cand.json, seed_verified.json | Topic grouping of references and candidate/seed metadata used for Figure 1 |
