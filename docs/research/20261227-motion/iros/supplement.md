# Which contact decisions survive the actuator queue?

*Supplementary methods and evidence for the [working manuscript](paper.pdf) on quadruped support transfer*

<!-- title-end -->

## S1. Selecting a program and releasing a foot

A front foot lands as the robot enters a turn. The controller must decide how to transfer support to the incoming diagonal. It can retain the existing gait or change the timing and force distribution of the next steps. Every program still checks the load on the receiving feet before permitting liftoff.

**A counterexample.** In simulation 14928, the target speed reached 0.9 m/s before a turn and a braking maneuver. Friction decreased with speed on the affected portion of the route. The contact estimate opened the decision window at 3.634 s. Eight milliseconds later, neither receiving foot carried any normal load. A test of immediate support rejected the original program.

The test omitted a property of the controller. The original program continued to wait for load. Its first release occurred at 3.670 s, when the right fore and left hind feet carried 42.65 and 86.16 N. Their combined load exceeded 65% of body weight. Both feet also passed the three-sample test. The robot finished the maneuver with a speed RMSE of 0.08894 m/s, just inside the 0.090 m/s bound.

The alternative program extended the planned overlap and passed the initial screen. Its first command difference occurred at 3.656 s. The feet lifted at 3.692 s. The run ended near 6.95 s on right fore calf contact. Longer waiting at the first transfer gave no guarantee about the next few steps.

### Test conditions

We restored the same position, velocity and simulator integration state before each branch. The nominal gait specifies 200 ms of swing and 50 ms of overlap. The delayed program adds 22 ms to the current due time. A change in the planned overlap need not translate into an equal change in the measured waiting time.

<!-- column -->

![Ground-truth receiving loads during an observed wait](figures/s-load.svg)

*Fig. S1. Normal forces at 2 ms intervals on the original program. Time zero is program selection. The earlier spike is followed by a loss of load. The shaded interval ends at liftoff. The policy has access only to the estimates.*

### Scope and provenance

We selected this example after reading the outcomes of the first three numbered training starts. Each start contributed four surfaces, three loading conditions and six continuations. Every action ran in closed-loop simulation. The analysis keeps all 216 assignments, including a start with 72 passes. The example demonstrates how a valid option can disappear from the menu. Three starts cannot establish how frequently this happens.

[Paired movies 01–05](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p14-u5-view-20261227) show the same initial states within each comparison. Each movie contains 180 frames at 25 Hz. A shaded final frame indicates the end of the saved trajectory. The video frame period exceeds the waiting interval in Fig. S1. We derive all times from the [recorded control signals](../../../../results/terrain_memory/p14/motion-20261227/u5/early/README.md). The [source ledger](../../../../results/terrain_memory/p14/motion-20261227/u5/early/published-traces.csv) identifies the original release volume and the digest of each trajectory.

We use the letters A, B and C for the scientific questions defined in the manuscript. The labels on the two movie panels only identify left and right.

<!-- page -->

## S2. What changed at the foot?

On the original low-traction strip, the only continuation that passed after natural loading was the original one. The screen retained options 4 and 5. A predictor with perfect knowledge of their outcomes could still choose only a failing action.

| Option | Kept | RMSE | Outcome |
|:---|:---:|---:|:---|
| 0 Original | No | .08894 | Pass |
| 1 Internal | No | .08306 | Load |
| 2 Compact | No | .10250 | Speed |
| 3 Both | No | .08680 | Calf |
| 4 Wait | Yes | .10130 | Calf |
| 5 Wait + internal | Yes | .10010 | Load, speed |

*Table S1. One simulated start after natural contact. RMSE is in m/s. A terminated path contributes only its recorded prefix to the continuous diagnostic. It fails the task.*

Option 1 illustrates why trajectory errors alone can be misleading. At 4.446 s the next receiving diagonal carried about 83.0 and 80.9 N. One of those feet had carried zero load at 4.442 s. The robot completed the route with lower speed error than option 0 while missing the loading requirement.

### A. Mechanical effect and information value

We apply a normal test and optionally add a pair of opposite forces along the line through two estimated contact points. Let the unit vector along that line be *d*. The additional net moment is

<div class="eq">ΔM = (p₁ − p₂) × λd = 0.<span>(S1)</span></div>

The two increments also sum to zero. Both equalities apply to planned forces. For each foot, an affine displacement along the line must remain in the estimated friction cone, below the normal load limit, and within the torque and target-position bounds. These convex conditions define intervals in λ. Their intersection determines the permitted stimulus. When the original request is infeasible we skip the adjustment.

<!-- column -->

The realized response differs even in sign. With the normal test fixed, the average extra forward request in the first 6 ms was 4.406 N on the rigid low-traction strip. The observed increase was −0.500 N. With yielding added the corresponding figures were 4.411 N and −0.361 N. Each difference compares two physical branches. A deployed estimator would see only one.

With option 3 fixed, active contact rescued one run on the rigid surface. On the yielding surface the same comparison reversed. The active run finished with an error of 0.0919 m/s. Option 0 already passed on both surfaces. These outcomes isolate a mechanical effect of testing. Evidence for an information benefit also requires matched visible and masked measurements under the same mechanical intervention.

### C. Does a wider menu improve selection?

In 35 of 36 menus at least one option passed. The screen removed all passing options in four menus, all at start 14928. We replayed the same rule scores against three nested menus.

| Eligible programs | Screen | Rerank | Changed |
|:---|---:|---:|---:|
| Original | 31 | 31 | 0 |
| Retain option 0 | 32 | 31 | 18 |
| Permit guarded waiting | 33 | 33 | 0 |

*Table S2. Pass counts out of 36 on a recorded action table. Changed counts refer to option identity. Eight compiled control replays checked the selected trajectories.*

The unscreened rule passed 33 cases. Retaining the original option improved screening alone. The unchanged risk score could remove that gain by promoting an alternative. Allowing guarded waiting and pricing reserve support recovered the performance of the unscreened rule. The revised rule still has to demonstrate additional benefit from reranking on new starts.

The [candidate table](../../../../results/terrain_memory/p14/motion-20261227/u5/early/screen.csv) and [revised masks](../C6.md) keep the original release protections. The independent simulation uses the same set of eligible programs for screening and reranking.

<!-- page -->

## S3. Decision value with partial observations

For one restored start and a fixed probe, write *U*<sub>gb</sub> for the executed return on surface *g* and continuation *b*. There are four surfaces and six continuations. A deterministic controller with identical inputs must issue the same choice. Let Π group the surfaces by the exact input available for that choice. With equal surface weights, an upper bound computed from the completed action table is

<div class="eq">V(Π) = ¼ Σ<sub>H ∈ Π</sub> max<sub>b</sub> Σ<sub>g ∈ H</sub> U<sub>gb</sub>.<span>(S2)</span></div>

The bound follows by maximizing over one shared action for each observation class. Refining a class permits a superset of decisions. Starting with the old packet, adding the new packet and finally revealing the surface therefore gives a nondecreasing sequence of optimal returns.

The bound allows a different lookup at every start. It also treats any difference in the stored precision as informative. A learned policy may be unable to separate those inputs reliably under noise or transfer the decision to another start.

In the first three U5 starts, the old packet already distinguished all four surfaces at stored precision. On those starts Eq. S2 leaves no room for a further increase in the lookup bound. A new packet could still improve a finite learner's ability to generalize. The [passive prediction comparison](../A5.md) fixes the target to a continuation under natural contact, even when the predictor receives a packet from a different physical branch.

### Screening and shared rankings

Suppose the score vector *s* is shared within an input class. The recovery module supplies a menu *G*<sub>g</sub> and costs *r*<sub>gb</sub>. A proposed assignment *b*<sub>g</sub> is attainable with strict winners if, for each alternative *j* in the same menu,

<div class="eq">s<sub>b<sub>g</sub></sub> − s<sub>j</sub> &gt; r<sub>g,b<sub>g</sub></sub> − r<sub>g,j</sub>.<span>(S3)</span></div>

<!-- column -->

Summing around a directed cycle shows that any nonnegative cycle in these lower bounds rules out a strict solution. Conversely, for a finite graph with all cycles strictly negative, one can add a sufficiently small positive margin to each edge. Longest path potentials then satisfy the strict inequalities. A consistent action-index tie rule can be reproduced by an arbitrarily small index-dependent perturbation.

The [enumerator](../../../../scripts/p14/information_bounds.py) scales binary costs to a shared integer unit and checks every action assignment for the four worlds. With six options, multiplying each integer edge by six and adding one suffices. Every simple cycle has at most six edges. A negative integer cycle remains nonpositive and a nonnegative cycle becomes positive.

Screening alone uses zero costs. With unrestricted shared scores, an arbitrarily large margin can preserve the screening order under the recorded costs. Thus the best attainable reranking value can only increase. A **fixed** policy can still suffer the loss seen in Table S2.

### B. Physical correction and policy learning

The event model recursively predicts outcomes at transfers 1, 2 and 4. Observed terminal losses and reach indicators preserve short paths. We fit the model on other starts and sample *k* of the six physical continuations without replacement in each observed context. With predictions *m* fixed before the draw, the corrected return is

<div class="eq">Z<sub>b</sub> = m<sub>b</sub> + (6/k) I<sub>b</sub>(U<sub>b</sub> − m<sub>b</sub>).<span>(S4)</span></div>

Its expectation equals the physical return because each branch has inclusion probability *k*/6. The estimator corrects the return used by the policy. It leaves the learned dynamics potentially misspecified. The variance calculation in the [main text](paper.pdf) applies to a fixed policy direction. The optimized policy requires new physical rollouts. The [comparison set](../B4.md) retains direct value prediction, one event, constant correction, inverse sampling weights, nearest neighbors and a strong fixed action.

<!-- page -->

## S4. Adding one actuator tick

The first two randomized blocks of the timing experiment contained 32 moving starts. Each speed stratum contained eight starts crossed with nine materials. We report these as exploratory prefixes of a larger frozen experiment. All [80 starts across four separate panels](../../../../results/terrain_memory/p14/motion-20261227/opening/README.md) contribute once to their respective studies.

![Strict passes with and without a queued 2 ms control interval](figures/s-queue.svg)

*Fig. S2. Changing swing and overlap from 152/24 to 200/50 ms gains five passes with immediate actuation and loses twelve on balance with a one-tick delay.*

At 200/50 ms, 41 of the 62 immediate passes failed after the delay. No delayed run rescued an immediate failure. Six of the eight starts accounted for the losses. Thirty-seven losses reached a joint limit, three stopped on a body or non-foot contact criterion, and one completed the route. Eight losses occurred before a recorded interaction with the designated material. Explaining all 41 by poor friction identification would overlook failures already present on approach.

At 0.7 m/s the revised timing increased delayed passes from 53 to 63 of 72. Pooling all four speeds makes the delayed contrast appear almost neutral, with 200 and 201 passes out of 288 for the two timings. A controller selected only by aggregate performance would conceal this reversal.

The four factorial cells help isolate the timing effect. At 0.9 m/s the swing-by-overlap difference of differences is −8.33 percentage points with immediate commands and −13.89 with queued commands. Extending both intervals has a smaller effect than the sum of the two separate changes.

<!-- column -->

### Estimating the command at application

For the queued position servo, the uncapped torque error at application is −60Δ*q* − 5Δ*v*. Using the commanded joint acceleration *a*<sub>q</sub>, we predict Δ*v* = *h a*<sub>q</sub> and Δ*q* = *h*(*v* + Δ*v*/2). We clip the predicted velocity change to ±0.8 rad/s and the resulting compensation to ±4 N·m. The original actuator and command limits still apply.

In a different block of 16 starts, five at 0.9 m/s, the [planned correction](../L4.md) increased delayed passes from 17 to 27 of 30 at that speed. The ten gains arose at four starts. No passing run was lost there. Of 19 pairs that completed both routes, the median paired change in torque RMSE at application was −1.435 N·m. The corresponding speed error changed by −0.0307 m/s. These continuous comparisons condition on common completion.

| Speed | Starts | Queued | Planned |
|:---|---:|---:|---:|
| 0.5 m/s | 7 | 40/42 | 38/42 |
| 0.9 m/s | 5 | 17/30 | 27/30 |
| 1.2 m/s | 4 | 0/24 | 0/24 |

*Table S3. The planned correction has a cost at the lower speed and does not recover the high-speed condition.*

### Body motion and task completion

On another 16 starts, [projecting the wrench request](../G4.md) reduced median combined roll and pitch variation from 3.731° to 0.685° on 76 jointly completed pairs with delay. Strict passes fell from 84 to 57 of 96. Of the 28 newly unsuccessful runs, twenty reached the end. With planned servo compensation, the corresponding pass counts were 90 and 91. Reducing trunk oscillation, preserving speed and avoiding premature termination remain separate outcomes.

The indicated torque is the instantaneous PD value under the simulated actuator limits. It differs from the average torque over ten substeps. Measuring the first quantity allows the queue correction to be checked against encoder history, while only a complete rollout answers the task question.

<!-- page -->

## S5. What does the observer learn?

We used seven observer settings and three seeds, each with a fixed budget of 4,800 updates and 4,096 samples per update. The full training set has 726,484 anchor times across 1,152 traces from 48 starting states. Each anchor takes a history from a 500 Hz packet stream. The seven time offsets are 0, 2, 4, 10, 20, 40 and 80 ms. A 100 Hz evaluation reads the current output at every fifth packet.

All models regress the current load, velocity and height residuals and predict support reliability. The forecast variant also learns mean upcoming load over 20 ms and cumulative slip over 80 ms. Training masks censored futures. Each model is applied to 128 diagnostic and 768 transfer trajectories. Repeating evaluations over models gives 18,816 model-trajectory combinations.

| Inputs and labels | Force, N | Speed, mm/s |
|:---|---:|---:|
| Mechanical estimate | 14.333 | 5.129 |
| Current packet | 3.612 | 4.854 |
| Three recent packets | 3.568 | 4.773 |
| Seven times | 3.320 | 4.061 |
| Seven plus forecast | 3.327 | 3.987 |
| Fixed material only | 4.386 | 5.135 |
| Shuffled only | 3.463 | 3.845 |
| Structured only | 3.623 | 4.037 |

*Table S4. Mean trajectory RMSE on 384 traces from 32 starts using the original veto. The last three settings train on 384 traces each with the auxiliary objectives.*

Restricted to the original veto, the forecast model reduced mean force RMSE by 11.006 N relative to the mechanical signal. All starts improved. Relative to the seven-time history, the three seed differences were +0.216, −0.241 and +0.046 N. The added target had a much smaller effect than changing the reference predictor.

The single-distribution models see fewer distinct training records than the pooled models. Matching the update count therefore leaves different amounts of information per fit.

<!-- column -->

![Sensitivity of a forecast comparison to training seeds](figures/s-seeds.svg)

*Fig. S3. The dots give three matched seed means. The dark segment resamples starts conditional on these fits. The lighter segment independently resamples starts and seeds. Both show the 2.5th to 97.5th empirical percentiles. Negative values favor auxiliary supervision.*

### Crossed sources of uncertainty

Let *X*<sub>si</sub> be the mean of 12 differences for seed *s* and start *i*. Write *X*<sub>si</sub> = μ + *a*<sub>s</sub> + *b*<sub>i</sub> + *c*<sub>si</sub>, using centered row and column means. Each row and column of the residual sums to zero. Draw *S* row indices and *P* column indices independently with replacement and take their full Cartesian product. The variance of the resampled mean is

<div class="eq">Σ a² / S² + Σ b² / P² + Σ c² / (SP)².<span>(S5)</span></div>

The residual contributes covariance only when both draw positions agree. The [implementation](../../../../scripts/p14/e4_crossed.py) checks the expression by enumerating a small matrix. Three seeds support a sensitivity analysis with limited resolution.

### Did the signal reach the controller?

At the actual 500 Hz clock on the original veto paths, limiting predicted load corrections to ±30 N increased the error from 3.28 to 11.87 N. The unrestricted nonnegative output identified none of the nine remaining load violations. In the first 16 starts of a separate control test, writing the limited force correction increased instantaneous strict passes from 91 to 93 of 96. Adding a slip cap of 3 cm per meter changed 84 passes to 76. All original and [supplementary criteria](../../../../results/terrain_memory/p14/motion-20261227/e4/README.md) remain available.

<!-- page -->

## S6. Replay of public Go2 logs

We replayed the [nine indoor recordings of Popescu et al.](https://doi.org/10.5281/zenodo.19336009) under their CC BY 4.0 license. The signals comprise inertial readings, orientation and joint state with an effort estimate. In simulation the observer knows its previous drive target. The logs instead provide an estimated motor torque. We test this substitution without attempting to recover the true drive commands. We issued no commands to the robot.

Each 2 ms query uses the latest received sample at or before the query. The primary reference is the length of the horizontal displacement chord measured by motion capture, divided by 0.2 s. A valid window needs optical samples bracketing every query. Gaps above 25 ms, jumps above 80 mm, invalid orientations and nonfinite readings invalidate the whole window.

For each recording, we compute the RMSE of predicted and observed chord speed. We average the recording values equally. Taking a norm removes sensitivity to a constant heading offset and loses information about direction. The [record-level table](../../../../results/terrain_memory/p14/motion-20261227/k6/README.md) includes vector and vertical errors separately.

| Record | Valid | Endpoint | Force only |
|:---|---:|---:|---:|
| L1 development | 468 | .01074 | .01065 |
| L2 | 544 | .01306 | .01296 |
| L3 | 777 | 1.84297 | 1.82122 |
| L4 | 866 | .01228 | .01222 |
| L5 | 492 | .01223 | .01226 |
| L6 | 451 | 2.38138 | 2.38352 |
| L7 | 1,319 | .01662 | .01657 |
| L8 | 1,374 | .01565 | 1.32173 |
| L9 | 1,949 | 1.67723 | 1.67683 |

*Table S5. Horizontal chord speed RMSE in m/s. L1 informed implementation. L2–L9 have 7,772 valid windows among 9,731 candidates.*

<!-- column -->

![Two velocity estimates with the same direct acceleration integration](figures/s-external.svg)

*Fig. S4. Each point represents a valid 0.2 s interval in L8. The two estimates use the same direct acceleration integration. Their inferred contact forces change the kinematic correction. The vertical estimate in the force-only variant first crosses 1 m/s at 218.408 s.*

### Strong comparators and long tails

The original endpoint estimator had a median recording error of 0.01614 m/s and a mean of 0.74643 m/s. Three of eight recordings reached a vertical estimate above 1 m/s in magnitude. The force-only variant reached this threshold in four. Its mean horizontal error was 0.90716 m/s. Correcting both force and integrated acceleration gave 4.79096 m/s and crossed the threshold in all eight. A bounded high-pass increment satisfied its own 0.048 m/s limit, while the full state estimate still diverged on several records.

A direct foot-center velocity weighted by knee effort achieved 0.02266 m/s with the recorded effort channel. Using foot pressure in addition gave 0.01814 m/s. The pressure reference uses an additional channel. The knee-effort reference uses the same class of recorded proprioception as the candidate estimator. Both references set a more demanding criterion than recovery from divergence alone.

For the secondary 2 s horizon, every one of 216 L7 candidate windows contained a gap. The original aggregation stopped on this case. A [separate recovery job](../K6.md) retains the failure and the missing values, preserving all 1,319 shorter L7 windows. The longer-horizon average covers seven recordings and 418 valid windows.

<!-- page -->

## S7. When correction loses authority

Let *v*⁻ be the propagated velocity and *z*<sub>i</sub> the base velocity inferred from a stationary foot. The observer assigns each foot a weight *w*<sub>i</sub> between zero and one from load and dwell time. It attenuates this weight using the difference *e*<sub>i</sub> = *v*⁻ − *z*<sub>i</sub>.

<div class="eq">q<sub>i</sub> = w<sub>i</sub> / [1 + (‖e<sub>i,xy</sub>‖/.12)⁴ + (|e<sub>i,z</sub>|/.10)⁴].<br>α = min(1, Σ q<sub>i</sub> / .90).<span>(S6)</span></div>

The componentwise correction toward the weighted velocity is capped at *gαc*, where *g* = 0.045 and *c* = 0.14 m/s. At negligible mass the observer omits the correction. This dependence on the current estimate can prevent reacquisition. Innovation rejection has also motivated explicit recovery strategies in [outlier filtering](https://www.ion.org/publications/abstract.cfm?articleID=11714).

**A scalar example.** Consider foot targets at zero and a constant upward acceleration error of 0.10 m/s². With two unit load weights and zero horizontal error, the local fixed point is approximately 0.00424 m/s. Yet above 0.5 m/s, even four unit-weight feet can remove at most 0.0000448 m/s in a tick. Each tick adds 0.00020 m/s. The positive error grows even though a locally attracting fixed point exists.

The model illustrates why local accuracy and the ability to regain a reference require separate tests. The construction uses an imposed acceleration error. It makes no assertion that a particular real sensor has this exact offset.

### A bound for the measured input history

Fix a sequence of packets, the original force reconstruction and the acceleration increments. Suppose the vertical posterior after tick *t*−1 is at least *L*. The next prior is at least *b* = *L* + *h a*<sub>z</sub>, with *h* = 0.002 s. The vertical residual magnitude for foot *i* is at least (*b* − *z*<sub>i,z</sub>)₊. Dropping the horizontal term and granting each foot unit weight gives the next lower bound

<div class="eq">M = Σ [1 + ((b − z<sub>i,z</sub>)₊ / .10)⁴]⁻¹,<br>L′ = b − gc min(1, M/.90).<span>(S7)</span></div>

<!-- column -->

Induction establishes the bound for the rest of the record. At every step the construction grants the largest favorable correction permitted by Eq. S6. It makes no assumption that the measured acceleration bias remains constant.

For all nine recordings, with momentum correction applied to both force and acceleration, the vertical estimate first crossed 1 m/s between 3.000 and 8.746 s. Starting at each crossing, the minimum of Eq. S7 over every remaining tick and every record was 0.99696 m/s. The estimate could no longer return to ±0.5 m/s on these fixed inputs. This statement concerns the estimator output alone. The optical reference plays no role in the [recurrence check](../basin.md).

### Changing the source of confidence

A different correction uses the relative velocities of loaded feet. For each pair, apply the same fourth-power attenuation to the difference between its two velocity estimates. Set the numerator to min(1, 2 min(*w*<sub>i</sub>, *w*<sub>j</sub>)/.90). Choose the pair with the highest score β and call its mean velocity *z*<sub>c</sub>. This score is unchanged by a common error in the prior velocity.

We add a correction toward *z*<sub>c</sub> with coefficient *g*(β−α)₊ and the same componentwise cap. The total gain stays below or equal to *g*. If all active targets for one component lie within *r* of the true velocity, the error after one step obeys

<div class="eq">|e⁺| ≤ max{r + c, |e⁻| − gcβ}.<span>(S8)</span></div>

Outside the band the two corrections point inward at saturation. Inside it the new value is a convex combination of the prior and bounded observations. Common slip, however, can fool even perfect pair agreement. [The test protocol](../K7.md) therefore retains a simpler alternative based only on load and contact duration.

The premise must apply to every target that contributes to the update. Two feet sliding together at the same velocity yield zero pairwise difference even when both imply a biased velocity. We retain a common-slip example as an explicit counterexample to universal recovery.

<!-- page -->

## S8. What would establish a joint result?

The control task is to maintain the requested motion over unknown bearing and traction, including recovery. A useful system must handle failed entry, premature loss of support, changes in slip and the cost of braking. We retain the original speed and direction references when a controller slows down.

### One execution sequence

The [integrated simulation](../U6.md) uses one command-time packet, the previous applied position targets, a force-only momentum correction and a one-tick queue. The previous section explains why this estimator remains a stress condition for transfer. The queue uses the planned compensation from Section S4.

At probe age *j*, a target with a delay of *d* ticks first acts during [*j* + *d*, *j* + *d* + 1). It can affect the last new packet only when *j* + *d* &lt; 3. A one-tick queue therefore leaves two command opportunities. The first new packet at 2 ms precedes any mechanical effect of a queued stimulus. We check its equality across interventions. At 8 ms the policy selects the program. A new actuator target can first appear at 10 ms.

The commanded liftoff is one deadline. We also examine the old diagonal's load at every 2 ms interval, integrating all ten simulation substeps. We flag the first of two consecutive intervals below 10% of body weight and examine 5% and 20% separately. A short loss of load need not imply permanent detachment.

We record the first different actuator target and the first joint torque difference of at least 0.1 N·m under the clipped servo calculation. A conservative rescue requires a gain on the whole task, matched predecision information, a timely decision, and a torque change before either arm reaches either deadline. Censored load transitions cannot establish that sequence. All harms remain in the main comparison.

<!-- column -->

### Separate falsification tests

**A. Active information.** Force the initial action while holding execution authority fixed. Let the high-level policy either see the extra packets or receive a masked input. Disable the recovery path that could reintroduce those packets. Report the interaction and visible active versus visible natural performance. A mechanical gain alone supports a different explanation.

**B. Policy learning.** Use the same physical label subset for the direct return, single-event, multi-event and model-free policies. Match the intervention clock and record all action scores. A lower forecast error matters only if ranking or risk assessment improves and the tested policy delivers a better motion outcome.

**C. Feedback.** Hold eligibility fixed and compare screening with graded recovery feedback. Compare against an unscreened policy separately. Report timely rescues, newly introduced failures and actions changed only after the two operational deadlines.

The full comparison uses newly generated moving starts and the frozen weights from the original [training protocol](../U5.md). Its learning branch depends only on an opportunity test on the training table. If the gate closes, the fixed and rule-based trials still address the physical and timing hypotheses. A skipped model fit supplies no evidence for or against a learned policy's performance.

### Interpretation

The evidence establishes a concrete selection error, sensitivity to a command queue, and a finite-record limit on velocity recovery. The provisional timing blocks come from different physical starts. The external recordings use other controllers and provide no counterfactual motor outcomes. We keep the combined effect on independent locomotion tasks open.

[Evidence and release records](../../../../results/terrain_memory/p14/motion-20261227/README.md) · [Research definitions](../../IROS.md) · [Related work](../literature.md) · [Implementation](../../../../scripts/p14/u6_control.py)

<!-- page -->

## S9. Training for the executable choice

Separate optimization and filtering create a mismatch. A probe can receive credit for enabling a continuation that the deployment screen later excludes. The joint update uses the same recovery information in the backup for each probe and in the distribution over the continuations. The actor choosing the probe still sees only pre-probe packets.

The [training comparison](../B5.md) inherits the original U5 opportunity test, action table, sampling draws and predictions from other starts. For a probe *a*, let *G*<sub>a</sub> denote the eligible continuations under guarded waiting. Let *r*<sub>ab</sub> be the original recovery cost for an eligible option. Define a normalized reference distribution *q* and a stochastic choice with network logits *l*.

<div class="eq">q<sub>a</sub>(b) ∝ 1<sub>Gₐ</sub>(b) exp(−λr<sub>ab</sub>/τ),<br>π(b | a, x, C) ∝ q<sub>a</sub>(b) exp(l<sub>b</sub>).<span>(S9)</span></div>

We use λ = 0.10 and τ = 0.025. The physical controller takes the largest allowed logit after deducting λ*r*/τ once. The [original low-level protections](../C6.md) apply to every option. For a closed decision the observed continuations have identical returns and the post-decision gradient vanishes.

### Choice of regularizer

Let *Z* be the corrected values from Eq. S4. The first policy learns the value of the executable decision under the current second policy.

<div class="eq">Q<sub>a</sub> = E<sub>π</sub>[Z<sub>ab</sub>] − τ KL(π ‖ q<sub>a</sub>).<span>(S10)</span></div>

This choice follows the general framework of [regularized decision processes](https://proceedings.mlr.press/v97/geist19a.html). The screen constrains the policy during optimization, consistent with work on [invalid action masking](https://arxiv.org/abs/2006.14171). The scientific comparison concerns their role in the coupled physical task.

<!-- column -->

Write *Z*<sub>q</sub> = Σ<sub>b</sub> *q*<sub>a</sub>(*b*) exp(*Z*<sub>ab</sub>/τ) and *p*<sub>b</sub>∗ = *q*<sub>a</sub>(*b*) exp(*Z*<sub>ab</sub>/τ) / *Z*<sub>q</sub>. Direct substitution gives

<div class="eq">Q<sub>a</sub> = τ log Z<sub>q</sub> − τ KL(π ‖ p∗).<span>(S11)</span></div>

With identical values *c* for every eligible action, the unrestricted maximum is *c*, independent of menu size. An ordinary entropy bonus instead changes the maximum by τ log 6 ≈ 0.0448 between one and six identical options. A probe can then be favored for leaving more choices, even when none yields a better trajectory.

This normalization also removes a common offset in the recovery costs. Absolute risk shared by all continuations must be reflected in the task return, the input state or the independent release protection. We include a uniform reference over eligible actions, an unnormalized entropy alternative and a sequential actor with identical execution-time processing.

### How the two policies interact

For each context the objective averages two terms. One averages the three conditional values equally, keeping each probe represented in the update. The other is the expected conditional value under the pre-probe policy plus its entropy bonus. The corrected returns enter both terms. The three alternative packets are training data. The controller receives only the packet from its own action.

All five paired initializations reuse the same individual two-of-six draws as their U5 counterparts. The new comparison has 32 further development starts and 43 programs per world. Its primary contrast keeps the deployment operator fixed and compares joint training to the original sequential multi-event policy. [Implementation and tests](../../../../scripts/p14/test_b5.py) cover forbidden probability mass, gradient checks and perturbation of hidden labels. Execution results depend on the training gate.

<!-- page -->

## S10. When can feedback change the winner?

For a nonempty eligible set *G*, let *a* maximize the original scores *s* and let the graded rule maximize *s*<sub>j</sub> − λ*r*<sub>j</sub>. With a single eligible action the two choices coincide. Otherwise write *m* for the gap between the largest and second largest score and Δ*r* for the range of costs in the menu. Every competitor *j* satisfies

<div class="eq">(s<sub>a</sub> − λr<sub>a</sub>) − (s<sub>j</sub> − λr<sub>j</sub>) ≥ m − λΔr.<span>(S12)</span></div>

Thus a strictly positive right-hand side leaves the first choice unchanged. A nonpositive bound requires an action-by-action check. The implementation records ties in native units. For a neural actor, *s* = τ*l*. A numerical gap from the hand-coded rule cannot be assigned to the network logits.

### An empirical obstruction

We examined the first sixteen numbered training starts of U5. The four surfaces and three probes produced 192 menus, of which 191 had a passing option. The original screen, including the fallback when the set was empty, excluded all passing options in 11 menus from four starts. Allowing guarded waiting removed this form of exclusion.

The original rule on the guarded menu then had eight singleton choices. Across the remaining 184, the smallest score gap was 0.012 and the maximum relative penalty was 0.007549. Consequently no choice could change by adding the recorded risk. This held even though the risk range exceeded one millionth in 81 menus.

The rule passed 177 of 192 recorded cases with guarded waiting and 178 with the original screen. The [first three examples](../../../../results/terrain_memory/p14/motion-20261227/u5/early/README.md) therefore diagnose a real exclusion error without establishing aggregate improvement. These are retrospective table calculations.

<!-- column -->

### Executed comparisons

The first eight numbered starts of the [independent rule panel](../../../../results/terrain_memory/p14/motion-20261227/c6/README.md) supplied four surfaces and two forced contact conditions each. For every menu, we compared 64 pairs of closed-loop simulations.

| Menu | Pass counts | New output | Gained / lost |
|:---|---:|---:|---:|
| Original | 60 / 60 | 0 | 0 / 0 |
| Keep 0 | 60 / 60 | 16 | 0 / 0 |
| Guarded | 61 / 61 | 0 | 0 / 0 |

*Table S6. The two pass counts are screening and reranking, each out of 64. New output counts different actuator command streams. These starts form a subset of the registered study.*

The guarded menu had four singletons. In the other 60 comparisons the minimum gap was 0.012 and the maximum penalty difference was 0.0062563. In contrast, keeping the original option without repricing reserve support changed 16 command streams. Neither strict improvements nor strict harms followed. Continuous motion costs may still change. Both controllers met the full control-tick budget in 56 of 64 pairs per menu.

### A separate bound on soft decisions

Let *p* be the screened soft policy and *q* its reweighting by exp(−λ*r*/τ). For a fixed return in [0,1], the absolute expected difference satisfies

<div class="eq">|E<sub>q</sub> U − E<sub>p</sub> U| ≤ TV(p,q)<br>≤ tanh(λΔr / (4τ)).<span>(S13)</span></div>

Rescale the likelihood factor to *X* in [1,*K*], with *K* = exp(λΔ*r*/τ). For fixed mean μ its mean absolute deviation is maximized by the two endpoint masses. Dividing by 2μ gives the maximum total variation at μ = √*K*. This [bound and its tests](../ranking.md) hold for fixed scores. A learned change to those scores or deterministic selection near a tie requires separate evaluation.
