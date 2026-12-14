# 3 Materials and Methods

## 3.1 Overview of the experimental framework

The study evaluated four machine-learning modules, each attached to a classical robotics component that an industrial controller already contains (**Figure 2**). A multilayer perceptron supplied initial joint estimates to a damped least-squares inverse-kinematics solver. Gaussian-process and MLP regressors learned the residual torque that a computed-torque controller failed to predict. An experience-learned sampling distribution biased an asymptotically optimal rapidly-exploring random tree. Bayesian optimization tuned the gains of a joint-space PID controller. Each module was benchmarked against its non-learning counterpart under identical, paired conditions, so that every reported difference could be attributed to the learned component.

In Figure 2, each row links a data source (column 1) to a learning module (column 2, orange outline), to the classical controller or planner that the module augments (column 3), and to the evaluation protocol and sample size (column 4).

![**Figure 2.** Learning-augmented control and planning framework.](figures/Fig01_framework.jpg){width=6.5in}

All code was written in Python 3.13 with NumPy 2.5.3 {{c:10.1038/s41586-020-2649-2}}, SciPy 1.18.1 {{c:10.1038/s41592-019-0686-2}} and scikit-learn 1.9.1, and executed single-threaded on a two-core cloud CPU without a GPU. **Table 5** lists the simulation and benchmarking settings, and **Table 8** lists the hyper-parameters of every learning model.

{{T5}}

## 3.2 Robot models and kinematic formulation

**Figure 3** shows the two robot models. The six-axis UR5 model was used only for the inverse-kinematics benchmark, whereas the two-link vertical-plane arm was used for dynamics, tracking control, gain tuning and configuration-space planning.

Figure 3a shows the UR5 kinematic chain computed from the DH parameters of Table 6, with frame origins as orange markers and joint axes as green arrows. Figure 3b shows the two-link vertical-plane arm with the link lengths, masses, joint angles and tip payload of Table 7. Both panels are explanatory drawings generated from the model parameters rather than CAD renderings.

![**Figure 3.** Robot models used in the simulation study.](figures_v2/Fig02_robot_configurations.jpg){width=6.5in}

**UR5 forward kinematics.** A frame was attached to each revolute joint following the Denavit–Hartenberg convention {{c:10.1115/1.4011045}}. The transformation from frame $i-1$ to frame $i$ and the base-to-flange transformation are

$$
{}^{i-1}\mathbf{T}_{i} = \mathrm{Rot}_z(q_i)\,\mathrm{Trans}_z(d_i)\,\mathrm{Trans}_x(a_i)\,\mathrm{Rot}_x(\alpha_i),
\qquad
{}^{0}\mathbf{T}_{6}(\mathbf{q}) = \prod_{i=1}^{6} {}^{i-1}\mathbf{T}_{i}(q_i) \qquad (1)
$$

with the parameters of **Table 6**. The position $\mathbf{p}$ and rotation matrix $\mathbf{R}$ of the tool flange are the translational and rotational blocks of ${}^{0}\mathbf{T}_{6}$. Joint configurations were drawn uniformly from the ranges in **Table 6**; these ranges keep the shoulder, elbow and wrist on a single kinematic branch, which removes most of the multi-valued ambiguity that would otherwise make the regression target ill-posed.

{{T6}}

**Two-link kinematics.** For the planar arm, $q_1$ is measured from the horizontal axis and $q_2$ is the relative elbow angle. The end-effector position and the translational Jacobian are

$$
\begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} l_1\cos q_1 + l_2\cos(q_1+q_2) \\ l_1\sin q_1 + l_2\sin(q_1+q_2) \end{bmatrix},
\qquad
\mathbf{J}_v(\mathbf{q}) = \begin{bmatrix} -l_1\sin q_1 - l_2\sin(q_1+q_2) & -l_2\sin(q_1+q_2) \\ l_1\cos q_1 + l_2\cos(q_1+q_2) & l_2\cos(q_1+q_2) \end{bmatrix} \qquad (2)
$$

so that $\det\mathbf{J}_v = l_1 l_2 \sin q_2$, and the fully extended and folded configurations are singular for planar position control.

**Two-link dynamics.** The simulated plant obeys

$$
\mathbf{M}(\mathbf{q})\ddot{\mathbf{q}} + \mathbf{C}(\mathbf{q},\dot{\mathbf{q}})\dot{\mathbf{q}} + \mathbf{G}(\mathbf{q}) + \mathbf{F}(\dot{\mathbf{q}}) = \boldsymbol{\tau},
\qquad \mathbf{F}(\dot{\mathbf{q}}) = \mathbf{F}_v\dot{\mathbf{q}} + \mathbf{F}_c \tanh\!\left(\dot{\mathbf{q}}/\varepsilon\right) \qquad (3)
$$

with $\varepsilon = 0.01$ rad s$^{-1}$; the smooth Coulomb term follows common friction-modelling practice {{c:10.1016/0005-1098(94)90209-7}}. A point-mass payload at the tool tip modified the effective mass, centre of mass and inertia of link 2. The controller's internal nominal model deliberately differed from the plant: link masses and inertias were perturbed by ±10 %, and the payload and both friction terms were omitted. This mismatch represents the gap between a CAD-derived model and a real arm carrying an unidentified tool {{c:10.1109/70.631234;10.1108/ir-03-2018-0037}}.

{{T7}}

## 3.3 Learned inverse kinematics

The end-effector pose was encoded as the nine-element vector $\mathbf{x} = [\mathbf{p}^\top, \mathbf{r}_1^\top, \mathbf{r}_2^\top]^\top$, where $\mathbf{r}_1$ and $\mathbf{r}_2$ are the first two columns of $\mathbf{R}$; unlike Euler angles or quaternions, this representation has no discontinuity or sign ambiguity. To avoid the $\pm\pi$ wrap of revolute joints, the MLP regressed $\mathbf{y} = [\sin\mathbf{q}^\top, \cos\mathbf{q}^\top]^\top$ by minimizing

$$
\mathcal{L}(\boldsymbol{\theta}) = \frac{1}{2N}\sum_{n=1}^{N}\left\lVert \mathbf{y}_n - f_{\boldsymbol{\theta}}(\mathbf{x}_n) \right\rVert_2^2,
\qquad \hat{q}_j = \operatorname{atan2}\!\left(\hat{y}_j,\ \hat{y}_{j+6}\right) \qquad (4)
$$

The MLP output then seeded a DLS solver {{c:10.1109/tsmc.1986.289285;10.1115/1.3143764}}, which iterated

$$
\Delta\mathbf{q} = \mathbf{J}^\top(\mathbf{q})\left[\mathbf{J}(\mathbf{q})\mathbf{J}^\top(\mathbf{q}) + \lambda^2\mathbf{I}\right]^{-1}\mathbf{e}(\mathbf{q}) \qquad (5)
$$

where $\mathbf{J}$ is the geometric Jacobian, $\mathbf{e}$ stacks the position error and the axis–angle orientation error, and $\lambda = 0.05$. A solve counted as successful when the position error fell below 0.1 mm and the orientation error below $10^{-3}$ rad within 150 iterations. The hybrid solver was compared with DLS started from the centre of the joint ranges ("home seed"), with DLS allowed up to five random restarts, and with the MLP prediction alone, on the same 500 held-out poses.

## 3.4 Learned residual dynamics for computed-torque control

The controller combined the computed-torque law with an optional learned term,

$$
\boldsymbol{\tau} = \hat{\mathbf{M}}(\mathbf{q})\mathbf{v} + \hat{\mathbf{h}}(\mathbf{q},\dot{\mathbf{q}}) + \Delta\hat{\boldsymbol{\tau}}(\mathbf{q},\dot{\mathbf{q}},\mathbf{v}),
\qquad \mathbf{v} = \ddot{\mathbf{q}}_d + \mathbf{K}_v\dot{\mathbf{e}} + \mathbf{K}_p\mathbf{e} \qquad (6)
$$

where $\hat{\mathbf{h}} = \hat{\mathbf{C}}\dot{\mathbf{q}} + \hat{\mathbf{G}}$, $\mathbf{e} = \mathbf{q}_d - \mathbf{q}$, $\mathbf{K}_p = 900\,\mathbf{I}$ and $\mathbf{K}_v = 60\,\mathbf{I}$ (natural frequency 30 rad s$^{-1}$, critical damping). Plain CTC sets $\Delta\hat{\boldsymbol{\tau}} = \mathbf{0}$. A decentralized PID controller with hand-tuned gains $K_p = (400, 250)$, $K_i = (200, 120)$ and $K_d = (40, 25)$ served as the industrial baseline. Substituting Eq. (6) into Eq. (3) gives the closed-loop error dynamics

$$
\ddot{\mathbf{e}} + \mathbf{K}_v\dot{\mathbf{e}} + \mathbf{K}_p\mathbf{e} = \mathbf{M}^{-1}(\mathbf{q})\left[\Delta\boldsymbol{\tau} - \Delta\hat{\boldsymbol{\tau}}\right] + \boldsymbol{\delta}(\mathbf{q},\dot{\mathbf{q}}) \qquad (7)
$$

so the tracking error is driven by the part of the model error that the learned term fails to cancel, with $\boldsymbol{\delta}$ collecting the small coupling caused by $\hat{\mathbf{M}} \neq \mathbf{M}$. The learning target was the residual torque

$$
\Delta\boldsymbol{\tau} = \boldsymbol{\tau} - \hat{\mathbf{M}}(\mathbf{q})\ddot{\mathbf{q}} - \hat{\mathbf{h}}(\mathbf{q},\dot{\mathbf{q}}) \qquad (8)
$$

computed from 24 000 samples logged at 200 Hz while plain CTC tracked six excitation trajectories (speed scales 0.6–1.6) with a 1.5 kg payload; measured accelerations carried Gaussian noise of 0.05 rad s$^{-2}$. Following the model-learning view of Nguyen-Tuong and Peters {{c:10.1007/s10339-011-0404-1}}, two regressors were trained on $\mathbf{z} = [\mathbf{q}^\top, \dot{\mathbf{q}}^\top, \ddot{\mathbf{q}}^\top]^\top$, with $\mathbf{v}$ replacing $\ddot{\mathbf{q}}$ online. The first was an MLP. The second was an exact GP for each joint {{c:10.1109/tpami.2013.218}}, with posterior mean and variance

$$
\mu(\mathbf{z}_*) = \mathbf{k}_*^\top\left(\mathbf{K} + \sigma_n^2\mathbf{I}\right)^{-1}\mathbf{y},
\qquad
\sigma^2(\mathbf{z}_*) = k(\mathbf{z}_*,\mathbf{z}_*) - \mathbf{k}_*^\top\left(\mathbf{K} + \sigma_n^2\mathbf{I}\right)^{-1}\mathbf{k}_* \qquad (9)
$$

and an automatic-relevance-determination (ARD) squared-exponential kernel

$$
k(\mathbf{z},\mathbf{z}') = \sigma_f^2 \exp\!\left(-\frac{1}{2}\sum_{d=1}^{6}\frac{(z_d - z'_d)^2}{\ell_d^2}\right) \qquad (10)
$$

whose length-scales $\ell_d$ were fitted by maximizing the marginal likelihood. Because exact GP inference scales cubically with the number of samples {{c:10.1016/j.neunet.2012.08.011}}, the GP was trained on 800 samples and the MLP on 22 000; 2000 samples were held out for both.

## 3.5 Experience-learned sampling for motion planning

Planning took place in the configuration space $\mathcal{C} = [-\pi, \pi]^2$ of the two-link arm (link radius 3 cm) inside a work cell containing three fixed objects (a pillar, a fixture and a conveyor post) and two randomly placed objects of radius 4–8 cm. Start and goal configurations were drawn around three recurring pick stations and three place stations, reflecting the repetitive structure of industrial cells. The path cost was the joint-space length $c(\sigma) = \sum_k \lVert \mathbf{q}_{k+1} - \mathbf{q}_k \rVert_2$.

RRT\* {{c:10.1177/0278364911406761}} used a steering step of 0.35 rad, 5 % goal bias and the rewiring radius

$$
r_n = \min\!\left\{\gamma\sqrt{\frac{\log n}{n}},\ 0.9\right\},\qquad \gamma = 4.8 \qquad (11)
$$

LS-RRT\* replaced half of the uniform samples with draws from a learned, problem-conditioned density

$$
p(\mathbf{q}\mid\mathcal{P}) = \beta_g\,\delta(\mathbf{q} - \mathbf{q}_g) + \beta_L \frac{1}{|\mathcal{S}_\mathcal{P}|}\sum_{\mathbf{s}\in\mathcal{S}_\mathcal{P}}\mathcal{N}\!\left(\mathbf{q};\ \mathbf{s},\ h^2\mathbf{I}\right) + (1 - \beta_g - \beta_L)\,\mathcal{U}(\mathcal{C}) \qquad (12)
$$

with $\beta_g = 0.05$, $\beta_L = 0.5$ and $h = 0.12$ rad. $\mathcal{S}_\mathcal{P}$ collects the waypoints of the $k = 5$ library solutions whose standardized descriptors (start, goal, and random-object positions and radii) lie closest to the new problem $\mathcal{P}$. The library held 150 solutions from a dense probabilistic roadmap (1200 nodes, $k = 12$). Retaining the uniform component preserves probabilistic completeness. LS-RRT\* was compared with RRT {{c:10.1177/02783640122067453}}, PRM {{c:10.1109/70.508439}} (500 nodes, $k = 10$) and RRT\*, each run once per problem from a shared random seed. To exclude problems without a solution, each candidate problem was first solved by an "oracle" PRM (2000 nodes, $k = 15$); problems that the oracle could not solve were discarded, and the oracle path length served as a reference cost. The oracle is a dense roadmap rather than a true optimum, so normalized costs below 1 are possible.

## 3.6 Bayesian optimization of controller gains

The six PID gains $\mathbf{K} = (K_{p,1}, K_{p,2}, K_{i,1}, K_{i,2}, K_{d,1}, K_{d,2})$ were searched in $\log_{10}$ space within $K_p \in [50, 2000]$, $K_i \in [1, 1000]$ and $K_d \in [2, 200]$. The scalar objective

$$
J(\mathbf{K}) = \frac{\mathrm{RMSE}(\mathbf{K})}{\mathrm{RMSE}_0} + w\,\frac{E(\mathbf{K})}{E_0},\qquad w = 0.3 \qquad (13)
$$

was normalized by the hand-tuned baseline gains ($\mathrm{RMSE}_0 = 48.4$ mrad and $E_0 = 114.6$ J over a 4 s run with a 1.5 kg payload), so that the hand-tuned controller scores $J_0 = 1.3$. BO fitted a GP with a Matérn-5/2 kernel to $\log J$ and selected each new point by maximizing expected improvement {{c:10.1023/a:1008306431147;10.1109/jproc.2015.2494218}},

$$
\mathrm{EI}(\mathbf{K}) = (f^{*} - \mu - \xi)\,\Phi(z) + \sigma\,\phi(z),\qquad z = \frac{f^{*} - \mu - \xi}{\sigma} \qquad (14)
$$

with $\xi = 0.01$ and $f^{*}$ the best value observed so far. BO started from 8 Latin-hypercube points {{c:10.1080/00401706.1979.10489755}} followed by 32 EI steps, and it was compared with random search and with a real-coded genetic algorithm {{c:10.1016/j.apm.2008.11.006}} at an equal budget of 40 evaluations, each repeated with 10 random seeds.

{{T8}}

## 3.7 Performance metrics and statistical analysis

Tracking accuracy was summarized by the joint-space root-mean-square error and the mechanical energy

$$
\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_{k=1}^{N}\lVert\mathbf{e}_k\rVert_2^2},\qquad
E = \int_{t_0}^{T}\left|\boldsymbol{\tau}^\top\dot{\mathbf{q}}\right|\mathrm{d}t \qquad (15)
$$

evaluated after a 1 s start-up transient ($t_0 = 1$ s). The Monte Carlo study used 30 paired trials in which every controller faced the same payload, friction, speed and phase draws. Because the RMSE distributions were skewed, non-parametric tests were applied following published recommendations for comparing algorithms {{c:10.1016/j.swevo.2011.02.002;10.1002/stvr.1486}}: the Friedman test across the four controllers {{c:10.1080/01621459.1937.10503522}}, followed by two-sided Wilcoxon signed-rank tests {{c:10.2307/3001968}} with Holm correction {{c:10.2105/ajph.86.5.726}}. Effect sizes are reported as Cliff's delta {{c:10.1037/0033-2909.114.3.494}},

$$
\delta = \frac{\#\{(i,j): a_i > b_j\} - \#\{(i,j): a_i < b_j\}}{n_a\,n_b} \qquad (16)
$$

with 95 % bootstrap intervals from 2000 paired resamples {{c:10.1214/aos/1176344552}}; $|\delta| > 0.474$ was treated as a large effect, a threshold consistent with the common-language effect size of Vargha and Delaney {{c:10.3102/10769986025002101}}. Optimizer comparisons over seeds used the Kruskal–Wallis {{c:10.1080/01621459.1952.10483441}} and Mann–Whitney tests {{c:10.1214/aoms/1177730491}}.

## 3.8 Data separation and leakage control

Each learning dataset was split into training and held-out subsets before fitting. The inverse-kinematics network was evaluated on 500 poses that were not used to fit its weights. The residual-torque models were evaluated on 2000 held-out samples; the GP and the MLP used different training budgets because exact GP inference scales less favourably with sample count. The planner's solution library was generated from problems drawn with a different random seed from the 60 evaluation problems, and each test problem was solved by every planner with a shared seed. Input standardization statistics were computed from training data only and applied unchanged to held-out data. The data-generation seeds, model hyper-parameters and raw trial-level outputs were stored with the code so that each table and figure can be regenerated.

## 3.9 Safety and fallback assumptions

The learned modules were treated as advisory components rather than safety authorities. The DLS stage remained responsible for meeting the final pose tolerances, actuator saturation was applied to all tracking controllers, and the learned planner retained a uniform-sampling component. A physical implementation would additionally require joint-position and velocity limits, collision checking against sensor-derived geometry, torque and thermal limits, watchdog supervision, prediction-confidence thresholds and a verified fallback controller or planner {{c:10.1109/tro.2017.2723903;10.1146/annurev-control-042920-020211}}. Simulation latency alone cannot establish deterministic real-time behaviour on an industrial controller.

## 3.10 Ablation design

The experiments were arranged so that each comparison isolates one learned component. For inverse kinematics, the contrasts were direct MLP prediction, home-seeded DLS, multi-start DLS and MLP-seeded DLS. For tracking, nominal CTC was compared with CTC plus MLP residual and CTC plus GP residual, with high-gain PID as an external baseline. For planning, the learned density was compared with uniform RRT\* sampling under the same collision checker, stopping rule and iteration budget. For gain tuning, the optimizers shared the objective, the parameter bounds and the evaluation budget. Trial-level distributions, medians, inter-quartile ranges and bootstrap confidence intervals were retained alongside point estimates, and GP predictive uncertainty was assessed separately through interval coverage.
