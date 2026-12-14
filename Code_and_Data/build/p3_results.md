# 4 Results

## 4.1 Learned inverse kinematics

**Figure 4a** shows that the direct MLP estimate improved only slowly with more data. The median position error fell from 122.5 mm with 2500 training poses to 69.2 mm with 60 000 poses, and the 90th-percentile error fell from 331.5 mm to 246.6 mm. Training converged in 73 epochs (77.6 s), and the validation coefficient of determination levelled off at 0.76 (**Figure 4b**). An error of several centimetres is far too large for direct use on a production line; the network is therefore valuable as an initial guess rather than as a solver, in agreement with the hybrid designs listed in Table 1.

In Figure 4a, both error measures were evaluated on the same 500 held-out poses and are plotted on log–log axes; Figure 4b shows the training loss and the validation R² per epoch for the model trained on 60 000 poses.

![**Figure 4.** Data efficiency and convergence of the MLP inverse-kinematics model.](figures/Fig02_ik_learning.jpg){width=6.5in}

**Table 9** and **Figure 5** compare the four solvers. Seeded by the MLP, DLS converged on 97.6 % of poses, against 85.4 % when it started from the home configuration. The mean iteration count dropped from 34.1 to 12.3, a 64 % reduction, and the median fell from 11 to 4 iterations (**Figure 5b**). Five random restarts recovered a similar success rate (97.4 %), but only at the original iteration count and with a 95th-percentile solve time of 41.5 ms, against 16.6 ms for the hybrid solver. **Figure 5a** also shows how the home-seeded solver failed: on 14.6 % of the poses it stopped far from the target (95th-percentile error 130 mm), which appears as a plateau that the hybrid curve does not have. The hybrid solver failed on 12 poses (2.4 %); these cases were not analysed further. Every converged solution met the 0.1 mm and 10⁻³ rad tolerances, so final accuracy is set by the numerical solver and not by the learning stage.

{{T9}}

Figure 5a plots the empirical cumulative distribution of the final position error on a log axis, with the 0.1 mm success tolerance as a dotted line; values below 10⁻³ mm are drawn at 10⁻³ mm, and the DLS-restart and hybrid curves nearly coincide. Figure 5b shows the DLS iterations per pose as box plots (median, inter-quartile range and whiskers at 1.5 IQR; outliers hidden) and omits the MLP-only method, which performs no iterations. Figure 5c gives the cumulative distribution of the single-thread solve time, including MLP inference for the hybrid solver.

![**Figure 5.** Comparison of four inverse-kinematics strategies.](figures/Fig03_ik_comparison.jpg){width=6.5in}

## 4.2 Accuracy and interpretation of the residual-dynamics models

Both regressors captured the residual torque closely (**Table 10**, **Figure 6**). On the 2000 held-out samples, the MLP reached $R^2 = 0.9979$ on both joints, with RMSEs of 0.233 N·m and 0.170 N·m, about 4.6 % of the residual standard deviation on each joint (5.12 N·m and 3.72 N·m). The GP was trained on 27 times fewer samples and reached $R^2$ values of 0.9938 and 0.9935. Its nominal 95 % predictive intervals covered 93.6 % and 92.7 % of the held-out points, which indicates slightly over-confident but usable uncertainty estimates (**Figure 6b, d**).

{{T10}}

Figures 6a and 6c show the MLP trained on 22 000 samples for joints 1 and 2. Figures 6b and 6d show the exact GP trained on 800 samples, with every tenth held-out point plotted with its 95 % predictive interval (±1.96σ). Dashed lines mark perfect prediction.

![**Figure 6.** Predicted versus measured residual torque.](figures/Fig05_residual_parity.jpg){width=6.5in}

The fitted ARD length-scales provide a physical reading of the model error (**Figure 7a**). For joint 1, the largest relevance (1/ℓ = 2.06) belongs to the joint-1 velocity; for joint 2, the largest (1.49) belongs to the joint-2 velocity, whereas all acceleration inputs have relevance values of 0.11 or less. This pattern is consistent with the sharp Coulomb-friction transition near zero velocity, which the nominal model omits, being the dominant nonlinear residual, while the ±10 % inertia error enters almost linearly through the acceleration. **Figure 7b** shows the full error distributions: the median absolute error of the MLP was 0.109 N·m and 0.065 N·m on joints 1 and 2, against 0.178 N·m and 0.121 N·m for the GP, and the 95th-percentile errors were 0.42 N·m and 0.41 N·m for the MLP against 0.94 N·m and 0.68 N·m for the GP.

In Figure 7a, relevance is the inverse of the fitted ARD length-scale of each standardized input; Figure 7b plots the absolute-error distributions of both models for both joints on a log axis.

![**Figure 7.** Input relevance and error distribution of the residual models.](figures_v2/FigN1_gp_relevance_errors.jpg){width=6.5in}

## 4.3 Trajectory tracking under model mismatch

**Figure 8** traces a representative Monte Carlo trial (payload 1.59 kg, friction scale 1.11, speed scale 0.85). Plain CTC followed the reference shape but lagged it by a payload-dependent offset (**Figure 8a**), and its error norm oscillated between roughly 10 and 100 mrad. Adding either learned residual lowered the error by about one order of magnitude throughout the trial (**Figure 8b**). The corresponding torque commands differed only marginally (**Figure 8c**): the learned term supplies a small, correctly timed correction rather than additional control effort.

In Figure 8, the grey band marks the 1 s start-up transient, which is excluded from every metric, and panel (b) uses a log axis.

![**Figure 8.** Closed-loop tracking in a representative trial.](figures/Fig04_tracking_timeseries.jpg){width=6.5in}

Across all 30 paired trials (**Table 11**, **Figure 9**), the median RMSE was 54.4 mrad for CTC, 36.4 mrad for PID, 5.45 mrad for CTC with the GP residual and 4.91 mrad for CTC with the MLP residual, which corresponds to reductions of 89.9 % and 91.1 % relative to CTC. Peak errors followed the same order, falling from 126.1 mrad (CTC) to 16.1 mrad (MLP residual). The high-gain PID outperformed the model-based CTC in all 30 trials, because the unmodelled payload and friction act directly on the CTC error dynamics of Eq. (7), whereas the PID integral term absorbs a slowly varying load.

{{T11}}

In Figure 9, points are individual trials (payload 1.03–1.97 kg, friction ×0.8–1.2, speed ×0.8–1.2, random phase); boxes show the median and inter-quartile range with whiskers at 1.5 IQR, grey lines join the same trial across controllers, and both panels use log axes.

![**Figure 9.** Tracking performance over 30 paired Monte Carlo trials.](figures/Fig06_montecarlo_distributions.jpg){width=6.5in}

The statistical analysis confirms these differences (**Table 12**, **Figure 10**). The Friedman test rejected equal performance of the four controllers (χ² = 88.8, p = 3.9 × 10⁻¹⁹). Each learned-residual controller beat both CTC and PID in every one of the 30 trials (δ = −1.00, Holm-adjusted p = 1.1 × 10⁻⁸). The MLP residual outperformed the GP residual in 29 of 30 trials, but the median paired difference was only 0.51 mrad and the effect size was small (δ = −0.20, 95 % CI [−0.29, −0.17]); the two learners are therefore practically equivalent in nominal operation.

{{T12}}

In Figure 10, markers show Cliff's δ and bars its 95 % bootstrap interval from 2000 paired resamples; negative values favour the first-named controller, dotted lines mark the large-effect threshold |δ| = 0.474, and the p-values are Holm-adjusted Wilcoxon signed-rank values.

![**Figure 10.** Effect sizes of the pairwise RMSE comparisons.](figures/Fig09_effect_sizes.jpg){width=6.5in}

**Figure 11** shows that the accuracy gain did not cost energy. All four controllers spent between 318.8 J and 324.7 J of median mechanical energy, and their median RMS torques agreed to within 0.2 N·m. The learned residual therefore removes model error without inflating actuator demand, a relevant property for duty-cycle-limited industrial drives.

In Figure 11, each small marker is one trial and the large crosses mark the controller medians.

![**Figure 11.** Tracking accuracy versus mechanical energy.](figures/Fig08_accuracy_energy.jpg){width=3.3in}

**Figure 12** separates the two sources of variation inside the Monte Carlo design. RMSE rose with payload for every controller, most strongly for plain CTC (Spearman ρ = 0.94) and PID (ρ = 0.73), and less strongly for the learned residuals (ρ = 0.50, p = 0.005 for the MLP; ρ = 0.65, p = 1.1 × 10⁻⁴ for the GP). Speed scaling in the range 0.8–1.2 had no significant monotonic effect on any controller (|ρ| ≤ 0.23, p ≥ 0.23). Payload, not speed, is therefore the variable that the residual model must cover.

The lines in Figure 12 are least-squares fits of log RMSE, and the legends report Spearman's ρ for each controller.

![**Figure 12.** Effect of payload and speed on tracking RMSE.](figures_v2/FigN2_payload_sensitivity.jpg){width=6.5in}

## 4.4 Robustness to payload and speed outside the training condition

The residual models were trained only at a 1.5 kg payload. **Figure 13** and **Table 13** show their behaviour across a 7 × 5 grid of payloads (0–3 kg) and speed scales (0.5–1.5). At the training payload and nominal speed, RMSE fell from 57.6 mrad (CTC) to 2.65 mrad (MLP residual), an RMSE ratio of 0.04–0.05 across the five speeds. The benefit shrank away from the training payload: the ratio rose to 0.23–0.29 at 3 kg and to 0.65–0.88 for the unloaded arm. At no grid point, however, did a learned residual perform worse than CTC or PID. The worst case for every controller occurred at 3 kg and 1.5× speed, where the MLP residual (40.0 mrad) still beat PID (76.8 mrad) and CTC (139.5 mrad), whereas the GP residual (65.6 mrad) degraded more. This degradation is consistent with the GP mean reverting towards its prior outside the training data.

{{T13}}

Figures 13a and 13b share a logarithmic colour scale (RMSE in mrad); Figure 13c shows their ratio on a diverging scale centred on 1. The outlined row marks the 1.5 kg training payload, so every other row is an extrapolation.

![**Figure 13.** Sensitivity of tracking accuracy to payload and speed.](figures/Fig07_robustness_heatmap.jpg){width=6.5in}

## 4.5 Experience-guided motion planning

Of the 127 candidate problems submitted to the oracle, 60 were solved; the 67 infeasible draws were discarded so that planner failures reflect the planners, not the problems. **Figure 14** shows one test problem in the workspace and in the configuration space. The C-space obstacle regions form narrow corridors, through which RRT found a long detour while PRM, RRT\* and LS-RRT\* found nearly identical short paths.

Figure 14a shows the workspace with the fixed cell objects in dark grey, the random objects in light grey and the arm postures along the LS-RRT\* path from light to dark orange. Figure 14b marks colliding configurations in grey on a 241 × 241 grid and shows the paths of all four planners from one shared seed.

![**Figure 14.** Example planning problem.](figures/Fig10_planning_scene.jpg){width=6.5in}

**Table 14** and **Figure 15** summarize the 60 problems. RRT was fastest per query (median 16 ms in total) but returned paths 24.2 % longer than the oracle's. PRM produced near-oracle paths (median ratio 1.026) but needed 317 ms and 42 141 collision checks per query, because it built its roadmap from scratch. Both RRT\* variants returned paths shorter than the oracle within 1500 iterations (median ratios 0.990 and 0.977). LS-RRT\* found its first feasible path sooner than RRT\* (median 10.8 ms against 15.1 ms; paired Wilcoxon p = 0.018, n = 59; median per-problem time ratio 0.73), needed fewer iterations (median 44 against 106, p = 9.1 × 10⁻⁵) and ended with shorter paths (p = 4.4 × 10⁻⁸, δ = −0.49).

{{T14}}

Figure 15a normalizes path length by the oracle PRM (dotted line) and omits failed runs. Figure 15b plots the fraction of problems solved against the time to the first path, and Figure 15c shows the collision checks per query (bars for medians, points for problems); both use log axes.

![**Figure 15.** Planning performance on 60 oracle-feasible problems.](figures/Fig11_planning_metrics.jpg){width=6.5in}

**Figure 16** resolves these medians problem by problem. LS-RRT\* reached its first path sooner on 42 of the 59 problems that both planners solved and in fewer iterations on 46 of them, with two ties. The advantage was therefore consistent rather than driven by a few easy cases, although RRT\* was faster on 17 problems.

Figure 16 uses log–log axes; the dashed line marks equal performance, and points below it favour LS-RRT\*.

![**Figure 16.** Paired comparison of LS-RRT\* and RRT\*.](figures_v2/FigN3_planning_paired.jpg){width=6.5in}

The anytime curves in **Figure 17** show both the strength and the cost of learned sampling. After 100 iterations, LS-RRT\* had solved 78.3 % of the problems against 48.3 % for RRT\*, and its median cost was already within 1.3 % of the oracle. Between 250 and 500 iterations, however, plain RRT\* overtook it in success rate: RRT\* reached 100 % by iteration 1000, whereas LS-RRT\* reached 96.7 % at that point and 98.3 % at the end. One problem (1 of 60) remained unsolved by LS-RRT\* within the budget, as did a different problem for PRM. Learned sampling also concentrates nodes in a small region, so each new node has more neighbours to rewire; this raised the median total time to 661 ms, against 407 ms for RRT\*. The learned sampler is therefore best suited to fast first-solution queries in repetitive cells, and its mixing weight $\beta_L$ should be reduced once a first path exists.

Figure 17b reports the median normalized cost among the problems already solved, with inter-quartile bands; because the early medians rest on fewer problems, the two curves are directly comparable only once both success rates approach 1.

![**Figure 17.** Anytime behaviour of RRT\* and LS-RRT\*.](figures/Fig12_planning_convergence.jpg){width=6.5in}

## 4.6 Bayesian optimization of PID gains

**Figure 18** and **Table 15** compare the three gain optimizers. BO reached a lower objective than random search and the GA in every seed. Its median final value was J = 0.466, against 0.607 for random search and 0.734 for the GA (Kruskal–Wallis H = 23.7, p = 7.2 × 10⁻⁶; Mann–Whitney p = 1.8 × 10⁻⁴ for each comparison with BO). BO was also highly repeatable: its inter-quartile range over seeds spanned only 0.4655–0.4659. All ten BO runs reached J ≤ 0.6, after a median of 12 evaluations; four random-search runs reached that level (median 26 evaluations), and no GA run did. Relative to the hand-tuned gains (J₀ = 1.3), the BO result corresponds to a 64 % lower objective.

{{T15}}

The lines in Figure 18a are medians over 10 seeds with inter-quartile bands on a log axis, and the dashed line marks the hand-tuned gains (J = 1.3); Figure 18b shows the final best objective of each seed, with the median as a bar.

![**Figure 18.** Sample efficiency of three PID-gain optimizers.](figures/Fig13_bo_convergence.jpg){width=6.5in}

One qualification applies. The best BO gains lie at the upper bounds of the proportional and integral search ranges ($K_p = 2000$ and $K_i = 1000$ for both joints; $K_d = 5.1$ and 35.2). The objective of Eq. (13) contains no explicit penalty on noise amplification, actuator bandwidth or stability margin, so the optimizer drove the loop to the stiffest gains allowed. Before such gains are deployed, the search box should be set from the drive's bandwidth and torque-ripple limits, or the objective should include a control-effort or robustness term, as in constrained BO formulations {{c:10.1109/tie.2022.3158007;10.1007/s10994-021-06019-1}}.

## 4.7 Computational cost and real-time feasibility

**Table 16** and **Figure 19** report single-thread latencies in Python. One control step took 0.37 ms with the MLP residual and 0.33 ms with the GP residual, against 0.065 ms for plain CTC, so both learned controllers use about one-third of a 1 kHz control period. The hybrid IK solver needed a median of 1.73 ms per pose, 21.6 % of an 8 ms (125 Hz) task-space update, and LS-RRT\* returned a first path in a median of 10.8 ms. Offline training costs were modest: 36 s for the residual MLP, 120 s for the GP and 78 s for the IK network. Two caveats apply. The timings refer to interpreted Python rather than compiled code, and the tails of the IK and planning time distributions exceed their budgets for a minority of queries (**Figure 19**), so a deployed system should run these modules asynchronously or with a fallback.

{{T16}}

In Figure 19, bars show the median single-thread latency on a log axis, dots show the per-query latencies of the hybrid IK solver (500 poses) and LS-RRT\* (60 problems), and black ticks mark the 1 ms, 8 ms and 100 ms budgets.

![**Figure 19.** Module latency against the real-time budget.](figures/Fig14_latency_budget.jpg){width=6.5in}

## 4.8 Overall comparison of the controllers

**Figure 20** condenses the controller comparison into five criteria, each scored relative to the best of the four controllers. CTC with the MLP residual scored highest on median RMSE, peak error and worst-case RMSE over the sensitivity grid, and tied with the others on energy. Its only deficit is compute headroom (0.64 relative to PID), which reflects its 0.37 ms step time. The GP residual offers predictive uncertainty, which the MLP lacks, but extrapolates less well to heavy payloads. PID and plain CTC occupy the opposite corner: both are cheap to compute but an order of magnitude less accurate.

Each axis of Figure 20 scores a criterion as the best value divided by the controller's value, so that 1 marks the best of the four; compute headroom is defined as 1 − step time / 1 ms, relative to the best controller.

![**Figure 20.** Multi-criteria summary of the four tracking controllers.](figures/Fig15_radar_summary.jpg){width=3.3in}
