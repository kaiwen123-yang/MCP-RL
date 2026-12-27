# When Can Contact Information Improve Support Transfer in Blind Quadruped Locomotion?

*Research manuscript for IROS preparation • Development evidence from simulated Unitree Go2 locomotion*

<!-- title-end -->

**Abstract** — A quadruped crossing unfamiliar ground has only a short interval in which a new contact measurement can change the next support transfer. We ask whether a deliberate load or traction test supplies useful information, whether a model of alternative actions improves selection, and whether whole-body feedback changes the command before the old support is released. We evaluate these questions by restoring identical moving states, separating mechanical interventions from access to observations, and tracing commands through the actuator interface. In 64 paired starting states, each crossed with 24 surface conditions, changing swing and overlap timing increased strict completion from 1,403 to 1,447 of 1,536 assignments. This gain came with higher tracking error at moderate speed. Across 32 additional starting states, a learned support veto reduced incorrect releases, while structured material randomization showed no clear advantage over independently shuffled parameters. In a separate intervention table, a retrospectively chosen fixed program for each starting state already passed every condition. This ceiling and the results of an online feedback comparison limit the evidence for incremental information value. We give a protocol that distinguishes action opportunity, information quality and successful execution, including failures that disappear under a change in contact simulation.

## I. Introduction

A foot can be touching the ground while sliding, unloading, or sinking. A controller must decide when to unload the opposite diagonal, how much tangential force to request and whether a different next swing remains possible. Correctly recognizing an unfamiliar surface is useful only insofar as the information arrives in time to influence these decisions.

In one of our turning trials the two feet about to remain in support carried 127.2 N at release. Two milliseconds earlier one of those feet had carried zero normal force. The estimate for that foot was 58.5 N. The robot reached the end of the route, yet violated a three-sample support condition. The pass count, contact label and instantaneous load gave different accounts of the same maneuver.

<!-- column -->

![Contact decisions and the deadline for changing support](figures/clock.svg)

*Fig. 1. A single loading opportunity. Only the high-level policy loses access to the new packet in the masked comparison. The low-level controller retains the same physical feedback. A closed window leaves the ongoing control program in place.*

Three questions motivate this work. **A.** Can an intentional loading or traction perturbation improve a time-limited choice enough to pay for its mechanical cost? **B.** Can physical continuations from the same state correct a multi-event world model and improve an event-level reinforcement learning policy? **C.** Can feedback about whole-body feasibility and recovery improve a command before commitment, relative to screening the same choices?

We investigate each link separately. An intervention table measures the maximum improvement the available actions could deliver. A paired observation contrast isolates the additional information supplied by a probe. An execution trace identifies whether a proposed change reached the motors in time. We also compare the effects of sensing, phase timing and contact mechanics under controlled substitutions.

We report evidence from simulation and use public physical measurements to delimit the interpretation. The new controller has not been tested on hardware. We retain unfavorable comparisons with tuned fixed policies. The current evidence supports improvements in timing and support estimation. It leaves the joint advantage of A, B and C open.

The same distinction applies to the ground model. If a different numerical representation of the ground changes failure rates under an unchanged controller, that difference belongs to a model sensitivity analysis.

<!-- page -->

## II. Related work

### Contact, traction and state estimation

STANCE connects estimated compliance to whole-body control [1]. Online identification of friction from smoothed contact dynamics addresses the low sensitivity of sticking contacts and the adverse effect of impact samples [2]. OCELOT separates evidence of loading from evidence of kinematic stationarity [3]. TRACE uses inertial and leg histories to reduce reliance on a single contact decision [4]. These distinctions matter for a foot that supports weight but moves relative to the floor.

Our controller uses modeled joint and inertial measurements, the command history and its own contact logic. It receives neither a terrain identifier nor a measured friction coefficient. Simulated contact forces supervise learning and score releases. The restricted controller has no access to them.

### Action-conditioned prediction

Terrain-grounded imagination separates the response of a robot from queries of terrain available during training [5]. MT-RWM models the dependence of the next state on the action and terrain geometry and applies a learned correction [6]. An analysis of Go2 predictors found that removing a terrain scan removed information about base height even on a flat surface [7]. These results motivate an explicit accounting of what the predictor can observe and when it can observe it.

Here the model predicts consequences over successive support transfers. A single candidate can perform well at the first transfer and exhaust the remaining leg reach at the second. The policy update uses a subset of physical branches and a control variate estimated on other starting states. The connection between importance sampling and doubly robust policy gradients is established [8]. We test its effect on action selection.

### Execution and adaptation

Recent results on strong stair controllers show that action selection can depend on the continuation, with gains on one layout that shrink on held-out layouts [9]. The EC-CHUNK interface audits which commands are consumed on a multirate control stack [10].

<!-- column -->

A stabilization layer for blind stair ascent combines contact prediction with constrained corrections [11]. Terrain-aware whole-body MPC has also demonstrated explicit torque constraints, contact estimation and delay prediction on Go2 with an elevation map [12].

Gait parameters can themselves change robustness. Comparisons across control architectures identify duty factor as an informative variable [13]. The question here is whether an observation adds value after a viable gait and a feasible menu of reactions are available. Our controller uses inverse dynamics with bounded force allocation and no elevation map.

## III. Physical and control model

We simulate a 15.206 kg quadruped with a floating base, 12 actuated joints and spherical feet of radius 22 mm. MuJoCo 3.2.3 advances at 0.2 ms. A control tick contains ten steps. A common locomotion controller generates a moving entry. We restore the integration state for each intervention. The same target speed and heading, terrain, actuator limits and observation clock apply to compared arms.

### A. Hidden contact mechanics

For a yielding cell, let *h* denote retained depression, *Y* the yield onset, *L* the depth-dependent increase in onset and *κ* a mobility. The local surface speed *u* is determined jointly with the normal force.

<div class="eq">u = clip{κ [Fₙ(u) − Y − Lh], 0, uₘₐₓ}<br>h⁺ = h + Δt u.<span>(1)</span></div>

The upper rate includes the remaining depth divided by the step duration. The contact solver uses the relative normal velocity between the foot and the moving surface. Coupled cells are solved iteratively. We report the largest residual over a trajectory. An earlier implementation updated height but left the surface speed out of the relative velocity. We compare the two using the same controller and by replaying identical recorded commands.

The depth update is unilateral. It omits suction, shear deformation and rebound. A public set of slow indentation and withdrawal measurements on wet ground [14] evaluates the force law under prescribed motion. Its foot geometry and loading speeds differ from the moving Go2 simulation. We separately evaluate the effect of the collision geometry on lower-leg contacts.

<!-- page -->

### B. Which observations can drive a decision?

At 500 Hz, an inertial and kinematic observer propagates velocity, corrects the motion using candidate stance feet and estimates ground reaction forces from joint dynamics. A separate acceleration consistency check reduces optimistic support estimates. A learned veto uses the three most recent packets. It cannot independently authorize a release that the mechanical checks reject.

On the original schedule, a planned swing lasts 152 ms and the nominal inter-diagonal overlap lasts 24 ms. The alternative uses 200 and 50 ms, respectively. For swing duration *T* and overlap *O*, a nominal cycle of a given leg lasts 2(*T* + *O*). Its planned duty factor is (*T* + 2*O*) divided by that duration. Actual liftoff can be delayed by incomplete contact, insufficient force allocation or a failed support check. We therefore measure loading, swing and waiting separately.

The loading check distinguishes the force integrated over the previous control interval from the force at the current instant. These can disagree near contact loss. We preserve both measurements and compare the estimate to the instant used by the release criterion.

### C. Actuation and the cost of a late decision

Each command specifies a joint position. At a given joint angle *q* and velocity *v*, a PD servo with gains *K* = 60 and *D* = 5 maps the target to torque. We project a requested torque onto the intersection of the actuator range and the interval induced by the allowable position targets. The resulting target and the target actually consumed are recorded separately in delayed execution.

With one tick of command delay, the torque when a command first takes effect can differ from the requested torque even in the absence of saturation. The difference before clipping is

<div class="eq">τ<sub>applied</sub> − τ<sub>request</sub> = −K Δq − D Δv.<span>(2)</span></div>

Here Δq and Δv are changes between issue and consumption. They can be measured after execution. They are unknown to the controller at issue. A prospective ablation estimates them from the planned acceleration or from the command in the queue. The original torque and position limits remain in force. A separate ablation removes the new correction while retaining the measurement cost.

<!-- column -->

## IV. An event-level decision protocol

### A. Active load and traction tests

After the acceleration phase, we arm the next front swing. The restricted observer triggers the test when the target foot is estimated to contact the floor after 80% of the nominal swing. The alternatives are natural loading, a bounded vertical load increment, and a vertical increment accompanied by a forward traction demand. We bound the change by the planned friction cone, torque and position command margins. A changed target need not result in a changed ground force. We record the actual normal impulse and the measured response before the packet closes.

The new decision reads the pre-event history and, if allowed, two packets sampled 2 and 6 ms after the event. It selects a continuation after 8 ms. Early support release closes the choice. We preserve the original route in the denominator when no useful packet is acquired.

For a probe *a* and observation setting *o*, let *J*(*a*,*o*) be the mean task utility. Compare a probe *P* with natural loading *N*, under visible *V* or masked *M* measurements. The difference of differences

<div class="eq">Δ<sub>info</sub> = [J(P,V) − J(P,M)]<br>− [J(N,V) − J(N,M)]<span>(3)</span></div>

measures whether access to new information helps more after the probe. We separately report *J*(*P*,*V*) − *J*(*N*,*V*). A positive interaction alone can occur when both probe arms are worse than natural loading.

For parent *i*, material *g*, probe *a* and continuation *b*, write the realized utility as *U*<sub>igab</sub>. For a fixed probe, an upper bound on the incremental value of knowing the material given the parent is

<div class="eq">D(a) = E<sub>i</sub> [ E<sub>g</sub> max<sub>b</sub> U<sub>igab</sub> − max<sub>b</sub> E<sub>g</sub> U<sub>igab</sub> ].<span>(4)</span></div>

This quantity is nonnegative because the oracle can always use a constant continuation. It is conditional on both the menu and the parent. A deployable controller that cannot identify the parent might still benefit from cues about its own state. The bound isolates a narrower claim about additional material information.
<!-- page -->

### B. Physical continuations and policy updates

The simulation branches from a shared integration state. The reference command, ground realization and initial policy history are identical within a comparison. We verify equality of the pre-intervention states and commands. For the second choice we also verify that the input packet and feasibility scores are identical across all tested continuations of the same probe.

We cross three schedules for the next four launches with two traction settings. Each has a version that caps the planned tangential to normal force ratio at 0.11. All retain the same load checks. The model predicts arrival, elapsed time, motion error, accumulated slip, work, joint reserve, actuator projection, incorrect releases and settlement at the first, second and fourth transitions. The recurrent state receives the chosen option and its own previous prediction. Absorption before a transition is recorded separately from the partial cost accumulated before stopping.

In the prospective protocol, a strict failure receives zero. A pass receives one minus half a bounded cost. The cost weights normalized velocity error, slip, projection and work by 0.45, 0.30, 0.15 and 0.10. We report the components to expose the consequences of these preferences.

For each context, choose *k* of the six continuations uniformly without replacement. Let *I*<sub>b</sub> indicate a sampled continuation and let *m*<sub>b</sub> be the predicted utility from a model fitted without the entire parent. Define

<div class="eq">Z<sub>b</sub> = m<sub>b</sub> + (6/k) I<sub>b</sub> (U<sub>b</sub> − m<sub>b</sub>).<span>(5)</span></div>

Since E[*I*<sub>b</sub>] = *k*/6, the expectation over the draw is *U*<sub>b</sub> for each fixed row and independent baseline. For any fixed direction of a policy gradient, let *c*<sub>b</sub> be the derivative of the action probability along that direction and let *d*<sub>b</sub> = *c*<sub>b</sub>(*U*<sub>b</sub> − *m*<sub>b</sub>). The variance of the estimated directional derivative is

<div class="eq">Var(Σ<sub>b</sub> c<sub>b</sub>Z<sub>b</sub>) = (36/k)(1 − k/6) S²<sub>d</sub>,<span>(6)</span></div>

where *S*²<sub>d</sub> is the sample variance of the six residual contributions, with denominator five. This follows from the joint inclusion probability *k*(*k*−1)/30 for distinct actions. Reducing state-prediction loss alone does not guarantee this variance decreases.

<!-- column -->

We use the corrected values in an entropy-regularized two-decision policy objective. Half the objective assigns equal probability to each first-stage option, ensuring that each conditional policy receives training. The other half optimizes the choice of the probe and the continuation jointly. A masked policy has the same network dimensions and input timing, with the new packet removed. The sampling identity does not guarantee that the optimized policy generalizes. New rollouts must establish that effect.

### C. Feedback before commitment

The first interface screens candidate options against constraints. A second interface also returns a graded score for each remaining action. Two local wrench problems examine a transfer to the incoming pair and a backup that retains the old support while removing the test foot. The problems incorporate estimated contact locations, the six floating-base balance equations, friction limits and twelve joint demand intervals. A fixed iteration budget returns residuals and a leg-reach forecast. These are local diagnostics of feasibility.

For the same physical parent, the two interfaces have no effect on utility if they issue identical command streams and the dynamics and termination logic are deterministic. With utility in [0,1], their absolute mean difference cannot exceed the fraction of matched executions with different commands. The first command divergence relative to support release therefore matters alongside the planned score.

### D. A geometric constraint on the request

When only two point contacts carry load, let *u* be the unit vector along their line, *p*₁ a point on it and *c* the body reference. The contact wrench obeys

<div class="eq">uᵀ [ M<sub>c</sub> − (p₁ − c) × F ] = 0.<span>(7)</span></div>

Both moment arms about the support line have zero projection on its axis. The solver cannot generate a missing component by any redistribution of these two forces. We use this identity to design an acceleration correction. At the current estimated state, we change horizontal acceleration and adjust the leg accelerations by damped inverse kinematics. The resulting scalar mismatch can be reduced algebraically. Effects on tracking, slip and motion still require separate measurements.

<!-- page -->

## V. Experiments

### A. Mission and outcome

Each eight-second mission begins with a speed ramp from a common moving start. A reference specifies forward motion, a turn, a slowdown and recovery, or both. The terrain begins at a world coordinate defined by the commanded path. A narrow strip, a wider strip, a region extending to the end and coverage from entry give different exposure durations. Neither predicted touchdown nor the behavior of a tested arm determines the location.

The first panel comprises 64 starting states. We balance commanded speeds of 0.3, 0.5, 0.7 and 0.9 m/s, four maneuvers and four spatial layouts. Each state is crossed with 24 conditions and three controllers, giving 4,608 assigned paths. The 24 include six dry/wet coefficient pairs informed by rubber-slider measurements [15], two null conditions, speed-sensitive friction and carrying effects, two thin-layer settings under two contact implementations and a deep-layer extrapolation. The distribution is a designed engineering test. It does not estimate the prevalence of any particular field surface.

Motion requires at least 90% of the target distance, at least 50% of recent commanded progress, maximum lateral error of 0.25 m or less, a velocity projection ratio between 0.9 and 1.1, valid transfers and completion without a prohibited stop. Strict success also requires a 100 ms windowed velocity RMSE at most 10% of the assigned speed and verified loading at each commanded liftoff. Each remaining foot must carry at least 10% of body weight for three consecutive ticks. The final combined load must reach 65%.

A second panel compares three training distributions and two reference gates on 32 new parents with twelve assigned tasks each. We fit each learned gate on 48 separate parents, reserve 16 for diagnostics and average the logits of three seeds. Each training distribution supplies 393,216 labeled anchors. The correlated regime has 391,647 distinct time indices because three runs stopped early. Each seed uses 3,800 updates of 2,048 samples. The shuffled arm preserves the empirical marginal of each randomized parameter within a material family and breaks its prescribed associations. One draw applies across a region.

<!-- column -->

### B. Endpoints and uncertainty

We pair arms within a parent and condition, average the differences within a parent, then weight parents equally. Descriptive 95% intervals use 20,000 resamples of entire parents. The comparison of continuous movement costs includes only pairs where both arms completed the physical route. We retain the completion counts because these comparisons condition on survival. The panels are developmental. The intervals have no adjustment for the number of contrasts.

### C. Timing changes motion and tracking

| Controller | Finish | Strict | Bad lifts |
|---|---:|---:|---:|
| Inertial and load estimator | 1,377 | 1,276 | 151 |
| With search, shear and veto | 1,432 | 1,403 | 24 |
| Same controller, new timing | 1,462 | 1,447 | 4 |

*Table I. Each row contains 1,536 assigned routes. Bad lifts count individual events. The three rows produced 62,235, 62,578 and 47,602 liftoffs.*

The timing change gained 54 passes and lost 10. The paired strict-success difference was 2.86 percentage points [1.50, 4.30]. Of the 44 net additional passes, 34 occurred at 0.9 m/s. At this speed the median longest wait in completed paths fell from 104 to 14 ms.

![Paired changes by target speed](figures/speeds.svg)

*Fig. 2. Timing intervention relative to the same controller with the shorter swing and overlap. Each speed has 16 parents and 384 condition pairs. Intervals resample parents.*

At 0.9 m/s the 336 pairs completing both routes showed a mean change of −0.0107 m/s in tracking error, −68.2 mm in cumulative slip and −51.6 J in absolute mechanical work. At 0.5 m/s, tracking error increased by 0.0083 m/s in 364 such pairs. The timing substitution jointly changes two parameters. A separate factorial test is needed to distinguish them.

<!-- page -->

## VI. What a completed route can conceal

### A. Support failures can precede release

Across 230,602 issued liftoffs in the two evaluation panels, 268 failed the three-tick loading requirement. At 251 of these events the instantaneous pair passed both loading checks at release. The failure occurred in the preceding two samples. In the revised timing group all four incorrect releases had this pattern.

![The missed contact in the T4 proxy condition](figures/release.svg)

*Fig. 3. Right hind foot on the wet T4 proxy, parent 16277. The vertical line indicates an issued lift of the opposite diagonal. Force is sampled from a stored trace at 500 Hz.*

Requiring the learned veto to approve the same diagonal on the previous tick as well would flag all four observed errors in the revised schedule. It would also flag 2,288 physically valid lifts on the recorded paths. We cannot infer how many subsequent errors such a delay would cause from a fixed trace. A gate that reduces instantaneous misclassification may still be a poor control decision.

The same parent produced opposite differences in strict performance under two surface conditions. Under one wet proxy, the original program violated a joint boundary at 4.646 s and the revised schedule passed. Under the second proxy both completed, and the revised schedule reduced cumulative slip from 0.1634 to 0.0826 m. It nevertheless failed the loading check illustrated in Fig. 3. The selected pair explains a mechanism and cannot estimate its frequency.

### B. Friction sensitivity and slip

At 0.9 m/s, the revised schedule passed all 16 dry and all 16 wet trials of one coefficient pair. Median cumulative contact-point slip was 0.0243 and 0.1886 m. Across the 384 high-speed conditions, adding a retrospective cap of 3 cm of total foot slip per metre of body progress reduced acceptable outcomes from 359 to 298. The original strict criterion remains unchanged.

<!-- column -->

### C. Learning a veto under domain variation

| Training regime | Motion | Strict | Bad lifts |
|---|---:|---:|---:|
| No learned veto | 318 | 290 | 42 |
| Original veto | 319 | 314 | 9 |
| Fixed surface | 319 | 302 | 22 |
| Shuffled marginals | 319 | 315 | 5 |
| Correlated parameters | 318 | 309 | 11 |

*Table II. Each row has 384 assignments. Network training history differs for the original veto. A three-seed ensemble makes a single decision on each trajectory.*

Compared with fixed-surface training, correlated randomization gained 14 and lost seven passes, a difference of 1.82 points [−0.26, 3.91]. Compared with shuffled parameters, it lost 1.56 points [−3.39, 0.26]. The shuffled model improved by 3.39 points [1.30, 5.73] over fixed training but by only 0.26 points [−1.30, 1.82] over the earlier learned veto. Motion success varied by one trial across all arms. The differences appear primarily in the stricter support assessment.

### D. Contact implementation affects attribution

In a separate 96-condition study, changing the normal contact calculation while retaining the controller changed strict passes from 27 to 92. At fixed commanded joint targets, conflicts between instantaneous and interval loads fell from 2,634 to 208. Low-speed physical foot experiments near 7 mm/s could not resolve the competing dynamic models. They did show withdrawal tension that neither unilateral implementation can reproduce.

The two larger simulation panels include 7,808 motions when training collection and diagnostic trajectories are included. We re-executed 532 unique failed command paths, covering 712 early terminations. Joint bounds accounted for 221. Of the other 491, 483 first reported a calf contact and five reported a trunk contact without a pose threshold violation. Three reached a height or angle threshold. The original scoring terminates on a prohibited collision. It cannot establish what would have happened after that event. The foot sphere can indent the local surface, whereas the original lower-leg geometry still meets a flat plane. A separate intervention tests the sensitivity to this choice.
<!-- page -->

## VII. Opportunity and deployment

### A. An upper bound can be small even when the robot benefits from a better controller

An earlier restricted-observation table contained 24 moving starts, four hidden surfaces and 18 intervention programs per surface. All 1,728 paths passed the prefix checks. One global program passed 90 of 96 conditions. Selecting a separate program for each parent after observing all its outcomes reached 96 of 96. Revealing the material could therefore add no strict passes over that retrospective bound. Additional utility from the later oracle was 0.00131 on the earlier table's own scale.

In a different online comparison with a protected low-level controller, fixed actions selected on training data passed 94 of 96 conditions. Both the screen and feedback arms passed 88. Nine command streams differed between them, six within the stated timing criterion. None of these changes altered strict success. The estimated information interaction for tangential excitation was 0.0470 [−0.0079, 0.1099] on that experiment's utility scale. The net probe effect was 0.0388 [−0.0185, 0.1032]. These intervals leave the sign unresolved.

The two studies have different sensor privileges and different parent sets. We report them as separate constraints on the interpretation of our experiments. In particular, a good estimate of the type of surface cannot create a useful action where the current menu contains none.

### B. Prospective integrated comparison

The new protocol reserves 96 parents for training, 32 for development validation and 64 new parents for physical simulation of online policies. After a fixed approach, it uses one natural and two active loading conditions crossed with six continuations on each of four surfaces. The optional activation of the learning stage depends only on the training table. The main training condition shows two of the six physical outcomes per context to the learner. All outcomes remain available for the separate opportunity audit. Generating that audit has a simulation cost.

The primary online estimand is the equal-parent mean difference between the learned probe and corrected continuation with feedback, and the best global pair selected on the complete training table. Other contrasts isolate A, B and C. Evaluating a policy on a branch table cannot by itself establish real-time execution.

<!-- column -->

### C. Comparison with public Go2 motion

For context we processed nine indoor Go2 recordings [16]. Of 1,023 two-second windows, 594 passed the five-stream alignment check. We compare only flat trotting windows with limited changes in speed and heading. Within the 0.45–0.55 m/s band, four external trials contributed 20 windows. Each simulation arm contributed 16 windows from eight parents. We summarize each trial or parent first.

| Source | Load Hz | Duty | Tilt SD |
|---|---:|---:|---:|
| Public Go2 recordings | 2.00 | 56.8% | 0.51° |
| Shorter timing | 2.79 | 52.3% | 1.53° |
| Revised timing | 2.00 | 57.4% | 3.65° |

*Table III. Tilt SD combines the standard deviations of roll and pitch in quadrature. Thresholds for the load proxy differ between the robot and simulation.*

Agreement in load frequency thus coexists with a larger discrepancy in trunk motion. The highest external window speed was 0.689 m/s. There is no matched hardware comparison for the 0.9 m/s stress result. No controller in this study was deployed on the robot that generated the public recordings.

## VIII. Limitations and conclusion

The material coefficients come from proxy measurements and constructed ranges. A rubber slider on wet tile does not calibrate a Go2 foot. The observation model includes a simulated attitude signal and high-rate inertial integration. Measured timing includes shared-host interference. A fixed command delay and a missed physical opportunity are distinct failures. Neither the aggregate success rates nor the solver residuals establish a hardware safety guarantee.

The strongest result so far is a paired change in motion and release quality under a fixed sensing interface. The opportunity audit explains why more accurate contact recognition may yield little control benefit. A positive joint result requires evidence that a probe improves a timely decision, that branch correction improves policy quality on new parents, and that the returned feasibility information changes an executable command with a net recovery gain. We retain explicit tests of all three claims.

<!-- page -->

## References and reproducibility

[1] S. Fahmi et al. [STANCE: Locomotion Adaptation over Soft Terrain](https://arxiv.org/abs/1904.12306). 2019.

[2] H. Kim et al. [Online Friction Coefficient Identification for Legged Robots on Slippery Terrain Using Smoothed Contact Gradients](https://arxiv.org/abs/2502.16843). 2025.

[3] E. Girgin and C. Kilic. [OCELOT: Odometry and Contact Estimation for Legged Robots](https://arxiv.org/abs/2605.21863). 2026.

[4] T. Kong, W. Kim and J. Hwangbo. [TRACE: Learned Proprioceptive Odometry for Legged Robots under Unreliable Contact Conditions](https://arxiv.org/abs/2608.05975). 2026.

[5] M. Heyrman and M. Hutter. [Terrain-Grounded Imagination: A Recipe for Training Perceptive Legged Locomotion through a World Model](https://arxiv.org/abs/2611.41771). 2026.

[6] Y. Liu et al. [MT-RWM: A Multi-Terrain Robotic World Model for Sample-Efficient Training of Quadrupedal Locomotion Policies](https://arxiv.org/abs/2612.14899). 2026.

[7] R. Kompella. [Scaling Quadruped World Models: A 120-Million-Parameter Predictive Model of the Unitree Go2](https://arxiv.org/abs/2612.11790). 2026.

[8] J. Huang and N. Jiang. [From Importance Sampling to Doubly Robust Policy Gradient](https://proceedings.mlr.press/v119/huang20b.html). ICML, 2020.

[9] Y. Wang. [Adapting Strong Receding-Horizon Quadruped Stair Policies: Action Selection, Dynamics Identification, Tracking Compensation, and Capability Retention](https://arxiv.org/abs/2612.40820). 2026.

[10] Y. Wang. [Execution-Constrained Action-Chunk Learning for Few-Episode Quadruped Locomotion Adaptation](https://arxiv.org/abs/2612.13137). Version 2, 2026.

<!-- column -->

[11] Y. Zhang et al. [A Differentiable Stabilization Layer for Blind Quadruped Stair Locomotion](https://arxiv.org/abs/2612.40524). 2026.

[12] N. Karydakis and K. Chatzilygeroudis. [Terrain-Aware Whole-Body MPC for Agile Quadrupedal Locomotion](https://arxiv.org/abs/2612.38079). 2026.

[13] J. Zhu et al. [Duty Factor Predicts Robust Constrained Quadrupedal Locomotion Across Gait Types](https://arxiv.org/abs/2609.22073). 2026.

[14] S. Godon, A. Ristolainen and M. Kruusmaa. [Dataset for the article Robotic Feet Modeled After Ungulates Improve Locomotion on Soft Wet Grounds](https://doi.org/10.5281/zenodo.12673097). Zenodo, 2024. CC BY 4.0. We analyzed the original-foot loading and withdrawal records.

[15] E. Sudoł et al. [What Makes a Floor Slippery? A Brief Experimental Study of Ceramic Tiles Slip Resistance Depending on Their Properties and Surface Conditions](https://www.mdpi.com/1996-1944/14/22/7064). Materials 14, 7064, 2021.

[16] M. Popescu et al. [Unitree Go2 Quadruped State Estimation](https://doi.org/10.5281/zenodo.19336009). Zenodo, 2026. CC BY 4.0. We recomputed synchronized window statistics.

### Evidence record

Links to articles identify the versions consulted, including preprints. The two external datasets supply context for fitting and diagnosis. The controller results come from the simulation studies.

[W2 methods and individual outcomes](https://github.com/kaiwen123-yang/MCP-RL/blob/main/results/terrain_memory/p14/contact-20261226/walk.md) • [D4 collision replay](https://github.com/kaiwen123-yang/MCP-RL/tree/main/results/terrain_memory/p14/motion-20261227/d4) • [Original comparison videos](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p14-walk-view-20261227)

[Physical branches and learned policies](https://github.com/kaiwen123-yang/MCP-RL/tree/main/docs/research/20261227-motion) • [Earlier action and observation ablations](https://github.com/kaiwen123-yang/MCP-RL/tree/main/results/terrain_memory/p14/round-20261226)

The evidence cutoff for the main text is the D4 replay. The new integrated comparison is a protocol. Its registered task counts do not constitute results.
