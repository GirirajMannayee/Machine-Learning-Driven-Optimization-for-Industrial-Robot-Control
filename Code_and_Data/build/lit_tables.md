@@LT1
Table 1 summarizes each study as stated in its title and bibliographic record (method, application and role of learning) and relates it to the hybrid solver of this work; each study is cited once per row.

Table: **Table 1.** Representative learning-assisted inverse-kinematics studies.

| Study | Method | Robot / application | Role of learning | Shared element with this study | Difference in this study |
|---|---|---|---|---|---|
| {{c:10.1016/j.neunet.2018.06.018}} | Deeply learnt DLS | Snake-like robots | Learning embedded in the DLS iteration | Learning combined with damped least squares | Learning used only for the initial guess; DLS unchanged |
| {{c:10.1016/j.measurement.2020.108821}} | Deep-learning DLS | Redundant robots | Network assists the DLS solution | DLS as final solver | Six-axis UR5 with branch-restricted sampling |
| {{c:10.1109/access.2020.2986421}} | Gaussian DLS with learned step size | Redundant robots | ML selects the step size | Learning improves DLS convergence | Fixed damping; learning changes the seed instead |
| {{c:10.1016/j.measurement.2024.114471}} | Bayesian-optimized deep network | Humanoid robotic arm | Direct singularity-free IK mapping | Neural pose-to-joint regression | Network output refined numerically to 0.1 mm |
| {{c:10.1109/access.2024.3521539}} | Deep reinforcement learning + DLS | 7-DOF arm | Policy combined with DLS | Hybrid learned–numerical solver | Supervised MLP, paired comparison with multi-start DLS |
| {{c:10.1016/j.robot.2019.103386}} | Generative adversarial networks | Robotic manipulator | Learns inverse kinematics and dynamics | Learned kinematic mapping | Accuracy, iterations and time reported per pose |
| {{c:10.3390/app11157129}} | FOA-optimized BP network | Industrial robot | Direct IK prediction | Neural IK estimate | Direct estimate shown to be insufficient alone |
| {{c:10.3390/machines10040241}} | Artificial neural network | Anthropomorphic manipulator (SAR-401) | Direct IK prediction | Pose features as network input | Continuous 6D rotation and sin/cos joint encoding |
| {{c:10.1016/j.robot.2019.07.015}} | Learning framework | Highly redundant mobile manipulator | Learned IK for redundancy | Learning for IK initialization | Non-redundant arm; failure modes quantified |

@@LT2
Table 2 summarizes each study from its title and record and relates it to the residual-torque design of this work.

Table: **Table 2.** Learned dynamics and neural compensation of model-based controllers.

| Study | Method | Robot / application | Role of learning | Shared element with this study | Difference in this study |
|---|---|---|---|---|---|
| {{c:10.1016/j.isatra.2019.07.030}} | Time-delay estimation CTC + adaptive RBF compensator | Rehabilitation exoskeleton | Online neural compensation | CTC with learned compensation term | Offline-trained MLP/GP residual, paired Monte Carlo evaluation |
| {{c:10.1007/s12555-021-0146-5}} | Adaptive RBFNN + computed-torque control | Manipulator joint with friction model | Adaptive approximation of friction and uncertainty | Friction as dominant residual | Friction learned implicitly, identified through ARD relevance |
| {{c:10.3389/fnbot.2020.577749}} | Cascade neural network + PD control | Robot manipulator | Compensation of PD control | Neural correction of a classical law | Comparison against a high-gain PID baseline |
| {{c:10.1007/s12555-019-0482-x}} | RBF network + PD control | Manipulator | Gravity and inertia compensation | Compensation of inertia error | Payload extrapolation tested on a 35-point grid |
| {{c:10.1017/s0263574724001905}} | BLL residual prediction | Industrial robot inverse dynamics | Hybrid model residual prediction | Rigid-body model plus learned residual | Residual used in closed-loop tracking, not only prediction |
| {{c:10.1109/tro.2024.3474851}} | Physics-informed GP regression | Robot inverse dynamics identification | Black-box estimator with physics prior | GP regression of dynamics | Exact ARD-GP with predictive-interval coverage reported |
| {{c:10.1109/lra.2018.2800106}} | Reinforcement learning | Model–plant mismatch compensation | Learned corrective action | Compensation of plant–model mismatch | Supervised residual learning with statistical testing |
| {{c:10.1163/016918609x12529286896877}} | Local GP regression | Robot model learning | Fast local dynamics models | GP model learning for control | Global exact GP on 800 samples, compared with an MLP |

@@LT3
Table 3 summarizes each study from its title and record and relates it to the experience-learned sampler (LS-RRT\*).

Table: **Table 3.** Planners that learn or bias their sampling.

| Study | Method | Robot / application | Role of learning or heuristic | Shared element with this study | Difference in this study |
|---|---|---|---|---|---|
| {{c:10.1109/tro.2020.3006716}} | Motion planning networks | Learning-based and classical planners | Neural sample generation | Learned bias inside sampling-based planning | Non-parametric k-NN density, no network training |
| {{c:10.1109/lra.2023.3322087}} | Transformer sampling dictionaries | Generalizable robot motion planning | Learned sampling dictionary | Problem-conditioned sampling | Recurring pick-and-place zones exploited |
| {{c:10.1109/tro.2025.3593109}} | Diffusion models | Robot motion planning | Learned and adapted motion priors | Prior experience guides planning | Uniform component retained for completeness |
| {{c:10.1109/tro.2024.3370026}} | Learned trajectory sampling distribution | Model predictive control | Generalizable sampling distribution | Learned sampling distribution | Used in RRT\* rather than MPC |
| {{c:10.1007/s11370-019-00281-y}} | Goal-oriented sampling | Manipulator motion planning | Heuristic sampling bias | Biased sampling for manipulators | Bias learned from oracle solutions |
| {{c:10.1016/j.jocs.2022.101937}} | Path-expansion heuristic sampling | Robot path planning (RRT\*) | Heuristic sampling bias | Improved RRT\* sampling | Anytime cost and success curves reported |
| {{c:10.1177/0278364919890396}} | Batch informed trees | Asymptotically optimal anytime search | Informed (heuristic) sampling | Anytime optimality | Learned rather than informed subset |
| {{c:10.1109/tro.2020.2974094}} | Learned proxy collision detection | Robot motion planning | Learned collision checker | Learning to cut planning cost | Exact collision checking; cost counted per query |

@@LT4
Table 4 summarizes each study from its title and record and relates it to the Bayesian-optimization protocol of this work.

Table: **Table 4.** Representative controller-tuning studies.

| Study | Method | Controller / application | Search strategy | Shared element with this study | Difference in this study |
|---|---|---|---|---|---|
| {{c:10.1016/j.eswa.2012.02.027}} | Multi-objective genetic algorithm | PID, robotic manipulator | Population-based search | PID tuning of a manipulator | GA used as a baseline at an equal budget |
| {{c:10.1016/j.automatica.2007.08.017}} | Constrained particle swarm optimization | Robust PID | Population-based, constrained | Robustness considered in tuning | Robustness absent from J; boundary optimum reported |
| {{c:10.1109/tie.2021.3050356}} | Bayesian optimization | Cascade controllers | Surrogate-based, performance-driven | BO for controller gains | Six-gain joint-space PID, 10 seeds |
| {{c:10.1109/tie.2022.3158007}} | Constrained Bayesian optimization | Cascade controllers | Safety-aware surrogate search | Safety concern in tuning | Unconstrained EI; constraint need identified |
| {{c:10.1109/lra.2023.3325991}} | Safe risk-averse BO | Controller tuning | Risk-averse acquisition | Data-efficient tuning | Expected improvement, paired optimizer comparison |
| {{c:10.1007/s10994-021-06019-1}} | BO with safety constraints | Robotics parameter tuning | Safe exploration | BO in robotics | Simulation-only, no safe-set construction |
| {{c:10.1109/tase.2024.3454176}} | Guided BO with digital twin | Controller tuning | Twin-assisted surrogate | Simulation supports tuning | Simulation is the only evaluation source |
| {{c:10.1007/s10472-015-9463-9}} | Bayesian optimization | Gait learning under uncertainty | Surrogate-based search | Few evaluations for robot learning | Deterministic simulated objective, statistical tests over seeds |
