"""Replace long figure/table captions with short titles; move the removed details into a text paragraph before each item."""
import re, pathlib
H = pathlib.Path(__file__).resolve().parent
FIG = {
 "FIG_LIT": ("Composition of the cited literature.",
  "Figure 1 groups the 180 references by publication period (panel a) and by the thematic groups of this section (panel b); the counts were computed from the Crossref records of the reference list."),
 "figures/Fig01_framework.jpg": ("Learning-augmented control and planning framework.",
  "In Figure 2, each row links a data source (column 1) to a learning module (column 2, orange outline), to the classical controller or planner that the module augments (column 3), and to the evaluation protocol and sample size (column 4)."),
 "figures_v2/Fig02_robot_configurations.jpg": ("Robot models used in the simulation study.",
  "Figure 3a shows the UR5 kinematic chain computed from the DH parameters of Table 6, with frame origins as orange markers and joint axes as green arrows. Figure 3b shows the two-link vertical-plane arm with the link lengths, masses, joint angles and tip payload of Table 7. Both panels are explanatory drawings generated from the model parameters rather than CAD renderings."),
 "figures/Fig02_ik_learning.jpg": ("Data efficiency and convergence of the MLP inverse-kinematics model.",
  "In Figure 4a, both error measures were evaluated on the same 500 held-out poses and are plotted on log–log axes; Figure 4b shows the training loss and the validation R² per epoch for the model trained on 60 000 poses."),
 "figures/Fig03_ik_comparison.jpg": ("Comparison of four inverse-kinematics strategies.",
  "Figure 5a plots the empirical cumulative distribution of the final position error on a log axis, with the 0.1 mm success tolerance as a dotted line; values below 10⁻³ mm are drawn at 10⁻³ mm, and the DLS-restart and hybrid curves nearly coincide. Figure 5b shows the DLS iterations per pose as box plots (median, inter-quartile range and whiskers at 1.5 IQR; outliers hidden) and omits the MLP-only method, which performs no iterations. Figure 5c gives the cumulative distribution of the single-thread solve time, including MLP inference for the hybrid solver."),
 "figures/Fig05_residual_parity.jpg": ("Predicted versus measured residual torque.",
  "Figures 6a and 6c show the MLP trained on 22 000 samples for joints 1 and 2. Figures 6b and 6d show the exact GP trained on 800 samples, with every tenth held-out point plotted with its 95 % predictive interval (±1.96σ). Dashed lines mark perfect prediction."),
 "figures_v2/FigN1_gp_relevance_errors.jpg": ("Input relevance and error distribution of the residual models.",
  "In Figure 7a, relevance is the inverse of the fitted ARD length-scale of each standardized input; Figure 7b plots the absolute-error distributions of both models for both joints on a log axis."),
 "figures/Fig04_tracking_timeseries.jpg": ("Closed-loop tracking in a representative trial.",
  "In Figure 8, the grey band marks the 1 s start-up transient, which is excluded from every metric, and panel (b) uses a log axis."),
 "figures/Fig06_montecarlo_distributions.jpg": ("Tracking performance over 30 paired Monte Carlo trials.",
  "In Figure 9, points are individual trials (payload 1.03–1.97 kg, friction ×0.8–1.2, speed ×0.8–1.2, random phase); boxes show the median and inter-quartile range with whiskers at 1.5 IQR, grey lines join the same trial across controllers, and both panels use log axes."),
 "figures/Fig09_effect_sizes.jpg": ("Effect sizes of the pairwise RMSE comparisons.",
  "In Figure 10, markers show Cliff's δ and bars its 95 % bootstrap interval from 2000 paired resamples; negative values favour the first-named controller, dotted lines mark the large-effect threshold |δ| = 0.474, and the p-values are Holm-adjusted Wilcoxon signed-rank values."),
 "figures/Fig08_accuracy_energy.jpg": ("Tracking accuracy versus mechanical energy.",
  "In Figure 11, each small marker is one trial and the large crosses mark the controller medians."),
 "figures_v2/FigN2_payload_sensitivity.jpg": ("Effect of payload and speed on tracking RMSE.",
  "The lines in Figure 12 are least-squares fits of log RMSE, and the legends report Spearman's ρ for each controller."),
 "figures/Fig07_robustness_heatmap.jpg": ("Sensitivity of tracking accuracy to payload and speed.",
  "Figures 13a and 13b share a logarithmic colour scale (RMSE in mrad); Figure 13c shows their ratio on a diverging scale centred on 1. The outlined row marks the 1.5 kg training payload, so every other row is an extrapolation."),
 "figures/Fig10_planning_scene.jpg": ("Example planning problem.",
  "Figure 14a shows the workspace with the fixed cell objects in dark grey, the random objects in light grey and the arm postures along the LS-RRT\\* path from light to dark orange. Figure 14b marks colliding configurations in grey on a 241 × 241 grid and shows the paths of all four planners from one shared seed."),
 "figures/Fig11_planning_metrics.jpg": ("Planning performance on 60 oracle-feasible problems.",
  "Figure 15a normalizes path length by the oracle PRM (dotted line) and omits failed runs. Figure 15b plots the fraction of problems solved against the time to the first path, and Figure 15c shows the collision checks per query (bars for medians, points for problems); both use log axes."),
 "figures_v2/FigN3_planning_paired.jpg": ("Paired comparison of LS-RRT\\* and RRT\\*.",
  "Figure 16 uses log–log axes; the dashed line marks equal performance, and points below it favour LS-RRT\\*."),
 "figures/Fig12_planning_convergence.jpg": ("Anytime behaviour of RRT\\* and LS-RRT\\*.",
  "Figure 17b reports the median normalized cost among the problems already solved, with inter-quartile bands; because the early medians rest on fewer problems, the two curves are directly comparable only once both success rates approach 1."),
 "figures/Fig13_bo_convergence.jpg": ("Sample efficiency of three PID-gain optimizers.",
  "The lines in Figure 18a are medians over 10 seeds with inter-quartile bands on a log axis, and the dashed line marks the hand-tuned gains (J = 1.3); Figure 18b shows the final best objective of each seed, with the median as a bar."),
 "figures/Fig14_latency_budget.jpg": ("Module latency against the real-time budget.",
  "In Figure 19, bars show the median single-thread latency on a log axis, dots show the per-query latencies of the hybrid IK solver (500 poses) and LS-RRT\\* (60 problems), and black ticks mark the 1 ms, 8 ms and 100 ms budgets."),
 "figures/Fig15_radar_summary.jpg": ("Multi-criteria summary of the four tracking controllers.",
  "Each axis of Figure 20 scores a criterion as the best value divided by the controller's value, so that 1 marks the best of the four; compute headroom is defined as 1 − step time / 1 ms, relative to the best controller."),
}
for f in ["p1_front_intro_related.md", "p2_methods.md", "p3_results.md"]:
    s = (H / f).read_text(encoding="utf-8")
    def rep(m):
        path = m.group(2)
        short, detail = FIG[path]
        n = re.match(r"\*\*Figure (\d+)\.\*\*", m.group(1)).group(1)
        return f"{detail}\n\n![**Figure {n}.** {short}]({path}){m.group(3)}"
    s2, k = re.subn(r"!\[(\*\*Figure \d+\.\*\*.*?)\]\(([^)]+)\)(\{[^}]*\})", rep, s)
    (H / f).write_text(s2, encoding="utf-8"); print(f, k, "figures")

LT = {
 "LT1": ("Representative learning-assisted inverse-kinematics studies.", "Table 1 summarizes each study as stated in its title and bibliographic record (method, application and role of learning) and relates it to the hybrid solver of this work; each study is cited once per row."),
 "LT2": ("Learned dynamics and neural compensation of model-based controllers.", "Table 2 summarizes each study from its title and record and relates it to the residual-torque design of this work."),
 "LT3": ("Planners that learn or bias their sampling.", "Table 3 summarizes each study from its title and record and relates it to the experience-learned sampler (LS-RRT\\*)."),
 "LT4": ("Representative controller-tuning studies.", "Table 4 summarizes each study from its title and record and relates it to the Bayesian-optimization protocol of this work."),
}
s = (H / "lit_tables.md").read_text(encoding="utf-8")
for key, (short, detail) in LT.items():
    s, k = re.subn(r"(@@%s\n)Table: \*\*Table (\d)\.\*\*[^\n]*\n" % key, lambda m: f"{m.group(1)}{detail}\n\nTable: **Table {m.group(2)}.** {short}\n", s)
    assert k == 1, key
(H / "lit_tables.md").write_text(s, encoding="utf-8"); print("lit tables done")
