# When Can Contact Feedback Improve Quadruped Support Transfer?

## Problem and scope

A quadruped entering a patch of unfamiliar ground has to decide how quickly to transfer weight, which foot should carry tangential demand and when the previous support can be released. A foot can touch down without accepting the next load. It can also carry substantial vertical force while slipping. Both events can cause the base to miss its velocity command, yet they call for different changes in the distribution of contact forces.

We study how much an observation acquired during load transfer can change a continuous locomotion outcome. We separate three questions. **A** asks whether deliberately changing the initial loading pattern provides additional information soon enough to improve the next action. **B** asks whether models of the next support exchanges can improve event-level policy learning when only a subset of physical continuations is available. **C** asks whether feedback from whole-body execution constraints can redirect a proposed action before the old support is released.

We use simulated contacts and count independently acquired moving states as the experimental units. Our principal mechanism study gives every method the same protected low-level controller. Separate experiments remove simulated translational state and contact force from this controller. These two observation contracts answer different questions. No physical robot measurements enter the evaluation.

## Related work and study design

Online estimation of friction can exploit differences between predicted and realized motion, as shown by [Kim et al.](https://arxiv.org/abs/2502.16843). A planted foot may still be moving. [OCELOT](https://arxiv.org/abs/2605.21863) combines evidence for contact with kinematic stationarity, while [CoKIO](https://arxiv.org/abs/2612.04854) treats commanded motion as a prior. These distinctions motivate separate measurements of actual contact, load and slip.

Prior work combines a structured stabilization layer with contact prediction for blind stair locomotion [Zhang et al.](https://arxiv.org/abs/2612.40524). Whole-body predictive control can jointly adjust stepping and forces under tight solver budgets [Karydakis and Chatzilygeroudis](https://arxiv.org/abs/2612.38079). We retain the same low-level command projection when comparing information channels. We also distinguish the time taken to generate a proposal from the first change in an actuator target.

Action-conditioned prediction and local correction near contact transitions feature in [MT-RWM](https://arxiv.org/abs/2612.14899). [Kompella](https://arxiv.org/abs/2612.11790) reports differences in predictor rankings across evaluation regimes. [Wang](https://arxiv.org/abs/2612.40820) shows that differences between counterfactual continuations can coexist with a failure to select the better action using observations available before contact. We therefore measure both a finite-menu information bound and the return of causal action selection. Execution timing and projection are also central to [execution-constrained action-chunk learning](https://arxiv.org/abs/2612.13137). The control-variate construction below builds on work on [doubly robust policy gradients](https://proceedings.mlr.press/v119/huang20b.html) and [Q-Prop](https://arxiv.org/abs/1611.02247).

## Method

### Controller and observation contracts

The simulated Go2 model has a floating base and twelve position-controlled joints. Dynamics are integrated at 5 kHz and a new target is issued at 500 Hz. A nominal command generator computes base acceleration, a contact-phased diagonal gait, swing trajectories, inverse dynamics and contact forces. For a joint with position $q$, velocity $\dot q$ and requested target $u$, the modeled actuator torque before saturation is $60(u-q)-5\dot q$. We project requested torques onto the intersection of the motor interval and the interval induced by admissible targets. This permits distinct attribution of target-range and motor-torque projections.

The protected controller receives simulated base state and normal reaction. At each release of an outgoing diagonal, the incoming feet must each exceed $0.10mg$ for three samples and jointly exceed $0.65mg$ at the decision sample. The previous force plan must allocate at least $0.80mg$ to the incoming pair and at most $0.20mg$ to the outgoing pair. In the restricted controller, the grant is computed with estimated loads. We independently test the original instantaneous load condition using measured simulated forces at every commanded lift. A single violating lift removes the trial from the strict endpoint. Completion, tracking, true support checks and termination causes remain available separately.

In the restricted branch we estimate translational velocity from the inertial increment

$$
\Delta v = \sum_j (R_j f_j+g)\Delta t - [R(\omega\times r)]_{k-1}^{k},
$$

where $f$ is measured specific force, $R$ is the ideal simulated sensor orientation, $\omega$ is angular rate and $r$ is the lever arm. Velocity and height receive weighted leg-kinematic corrections. A finite-difference inverse-dynamics residual estimates contact load from joint encoders and the last issued drive target. An optional correction compares current specific force with that of a contact-disabled model evaluated under the previous target. The acceleration observation supplies only three linear combinations of contact forces. For a prior $F_0$, a block response matrix $G_i=J_{\rm IMU}M^{-1}J_i^\top$, a positive diagonal scale $D$, and measured contact-related acceleration $y$, the correction is

$$
\hat F= F_0+D G^\top (G D G^\top+\lambda^2 I)^{-1}(y-GF_0).
$$

For the release gate, a correction can reduce the estimated load on a leg. It cannot promote an unsupported leg based solely on the fitted acceleration. We evaluate the role of projection, a vertical innovation veto, a fixed margin and the age of the added inertial measurement separately.

### Contact model and matched histories

The surface is an instrumented horizontal strip. Tangential reaction is limited by a friction disk. For a surface cell supporting normal reaction $N$ above yield onset $Y$, the synthetic downward displacement increment is

$$
\Delta h=\min\{h_{\max}-h,\ \Delta t\min(0.36,\kappa [N-Y]_+)\}.
$$

The 0.36 bound has units of m/s. The lower stop can support load after yielding, so we report whether the maximum depth was reached. This model isolates two contact mechanisms. It does not represent soil flow, later recovery or a calibrated material.

Each moving parent supplies a complete integration state and identical controller initialization. Replaying the prefix fixes the approach and the original motion command. A geometry-only contact latch records whether the watched foot contacted the ground during the previous ten substeps. We preserve the original low-frequency trigger as a comparison. The latch changes the event time passed to the upper controller, leaving the low-level support gate unchanged. For the short-patch experiment, an unperturbed pass fixes strip location before intervention. Its coordinates are unavailable to the actor.

### A. Distinguishing mechanical and informational effects

Let $i$ identify a parent, $s$ one of four equally weighted hidden surfaces, $a$ a probe and $b$ a continuation. The three probes use nominal weight transfer, higher initial loading on the incoming foot or opposing tangential requests on the incoming diagonal. Six continuations cover the original command, vertical and tangential demand reductions, their combination, a brief retention of old support and retention with temporary speed reduction. The actor selects $a$ from the old history. At 8 ms after the common event it selects $b$ using packets through 6 ms. A release of the old support can close the window earlier.

For a fixed probe we define two controls, one with the newly arrived packets and one with the same delay and a masked choice history. The protected low-level state feedback remains identical. The interaction for a probe $a$ relative to the nominal probe $0$ is

$$
\Delta_{\rm info}(a)=(J_{a,+}-J_{a,-})-(J_{0,+}-J_{0,-}).
$$

We additionally measure $J_{a,+}-J_{0,+}$. The interaction alone could be positive while the probe reduces net utility. The trained masked and full selectors are separate policies. This estimates the effect of access to the extra channel during policy learning and execution.

**Finite-menu bound.** For a fixed parent, let $U_{isab}$ be the realized return including all consequences of protection and clipping. Define

$$
V_i^0=\max_{a,b} E_s U_{isab},\qquad
V_i^1=\max_a E_s \max_b U_{isab},\qquad
V_i^2=E_s\max_{a,b} U_{isab}.
$$

Then $V_i^0\le V_i^1\le V_i^2$. For any fixed $a,b$, the realized continuation cannot exceed the best continuation for that surface and probe. Taking the mean over surfaces followed by the maximum yields the first inequality. Maximizing the probe separately in each surface yields the second. The first inequality is tight if an optimal fixed pair attains the surface-wise maximum for its probe and that probe also maximizes the second expression. Conversely, an optimal fixed pair must meet those conditions when the two values are equal, since every omitted per-surface difference is nonnegative.

These bounds condition on parent identity. A policy that performs poorly at using the approach may improve by more than $V_i^1-V_i^0$ when given another observation. Such an improvement need not come from identifying the ground.

### B. Learning from sparsely sampled physical branches

An action-conditioned model estimates return and failure, with optional auxiliary targets at the first, second and fourth subsequent support exchanges. These include exchange occurrence and elapsed time, speed error, cumulative slip and work, sink, minimum height and joint projection activity. Early terminations retain a separate reachability indicator. In the sparse experiment the learner sees two of the six continuations drawn uniformly without replacement for each parent, surface and probe. The remaining outcomes are hidden until scoring.

For each continuation let $I_b$ denote inclusion and $m_b$ a cross-fitted prediction that excludes the current parent group. We construct

$$
Z_b=m_b + 3 I_b(U_b-m_b).
$$

Conditioning on the finite population of returns and a predictor independent of the current draw gives $E[Z_b]=U_b$ by the inclusion probability $1/3$. For fixed continuation probabilities $\beta_b$, define $r_b=\beta_b(U_b-m_b)$ and $S_r^2=\sum_b(r_b-\bar r)^2/5$. The variance of $\sum_b\beta_b Z_b$ is $12S_r^2$, using the variance of the mean of two draws from a finite population of six. This expression clarifies why a low mean prediction error need not yield a lower-variance update. A model that misses a rare, heavily weighted alternative can increase the variance. The same derivation holds componentwise with fixed probability gradients. Reusing a finite sample for optimization does not confer unbiasedness on the resulting trained policy.

A two-decision policy optimizes the expected terminal utility on the observed histories,

$$
\hat J_i=\tfrac14\sum_s\sum_a \alpha(a|h_i)\sum_b
\beta(b|h_i,a,y_{isa}) Z_{isab}.
$$

The optimizer receives an annealed entropy term for each decision. Groupwise cross-fitting holds out the entire evaluation group and additionally excludes the group whose outcome provides the correction. The online controller evaluates only the observation sequence produced by its own chosen probe.

### C. Feedback before support release

The upper controller sends a preferred continuation to the low-level solver. At the decision point, each alternative is evaluated with the same body state, stance, gait phase, previous command and available information. The previews advance no dynamics and issue no motor commands. The solver returns residual base wrench, torque projection, short-horizon joint margin, predicted overload and traction demand, and an upper estimate of vertical load that other legs can sustain.

Holding tangential demand and joint acceleration fixed gives the joint request $\tau_j(n)=\tau_j(F_z)-J_{zj}(n-F_z)$. Intersecting admissible torque intervals gives each other stance leg an upper bound for $n$. The sum ignores coupled moment balance. We therefore use it only as a risk feature and measure recovery from the executed trajectories. Both the filter and feedback arms perform identical candidate computations. A filter can reject the actor proposal and restore nominal control. The feedback arm can instead choose a lower-risk direction. The [fixed score and weights](../Z.md) were recorded before online evaluation.

For protocols with identical initial states, exogenous evolution and cost definitions, let $D$ be the event that the actual command trajectories differ. Deterministic rollout implies identical returns when $D$ does not occur. For a bounded return in $[0,1]$ this gives $|E(U_1-U_0)|\le P(D)$. If the only permitted change is a timely rewrite, missed or ineffective rewrites cannot increase this bound. The comparison is invalid when controllers differ before the feedback slot, which is why we separately audit prefix equality, command divergence and timing.

### Endpoints and limitations

The primary locomotion endpoint combines trajectory completion, progress, direction, attainable speed, actuator validity, the original support gate and a tracking error limit of 10% of the commanded peak speed. The physical table uses $U=0$ on failure and $U=1/(1+L)$ otherwise, with $L$ defined in the [frozen protocol](../P.md). We report changes in pass rate, gains, new failures and differences in motion quality. Comparing mechanical cost only on pairs where both methods complete the trial is a descriptive conditional analysis.

Repeated surfaces, velocities and continuations within one parent are paired observations. We resample whole parents and aggregate training replicas within each parent. Intervals for development data and cross-fitted models describe the observed group distribution. Confirmatory claims will require independently sampled routes, physical parameters and a fully specified sensor interface.
