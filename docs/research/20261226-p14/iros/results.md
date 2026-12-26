# Simulation evidence

## Platform and outcome definition

The controller and physical model run at 500 Hz and 5 kHz, respectively, on a simulated Go2 with a mass of 15.206408 kg. We acquired moving states using the existing low-speed controller, then branched the control and contact interventions from identical integration states. The tests use flat surfaces with synthetic, hidden contact parameters. They do not establish robot performance on physical soil or ice.

We define *motion success* as completion without a prohibited interruption, at least 90% of commanded progress, at least 50% of recent commanded progress during the final two seconds, a maximum lateral deviation of 0.25 m, and velocity attainment in [0.9, 1.1] under the original support and actuation checks. For the *strict endpoint* we also require the true support checks before each lift and a speed tracking RMSE at most 10% of the peak command. RMSE uses the vector tracking error over non-overlapping 100 ms windows after the acceleration interval. We report conditional costs on matched complete trajectories separately from the binary outcome. Slip is the time integral of the planar contact-point speed summed over the feet in contact. The mechanical work measure integrates the absolute value of the jointwise product of applied torque and velocity. It is not battery energy.

### What limits high-speed execution?

A reconstruction of 1,632,000 control frames in 208 original hard-floor rollouts separated the tighter position-target constraint from the motor-torque constraint. At 1.2 m/s, 56,816 of 67,997 projected joint requests in the fresh-parent short trials were limited by the position-target interval. The fraction of affected control frames, 35.10% at the median, therefore does not measure motor saturation.

All 624 additional short gait trials passed the motion criterion. The development rule selected a longer swing segment and lower clearance parameter while preserving the 176 ms nominal sum of swing and overlap durations. In a separate eight-parent comparison using 60 s commands with turns and decelerations, both controllers succeeded at both peak speeds (32/32 combined). At 0.9 m/s the selected controller reduced mean absolute mechanical work by 14.1%, integrated slip by 6.4% and the time-integrated absolute torque correction by 52.8%, with an increase in tracking RMSE of 0.00109 m/s. At 1.2 m/s the reductions were 7.8%, 6.3% and 29.7%. These results establish a useful engineering comparison with privileged feedback. They do not isolate the contribution of contact information.

### When do traction and support lead to different outcomes?

The unperturbed and sham surfaces reproduced the original states and commands in all 144 comparisons. All 864 modified-surface trajectories reached the physical strip, and none differed in actuator target before its first strip contact. At 0.5 m/s, the motion criterion was met in all 24 trials at each of μ=0.32 and μ=0.055. Median slip was 0.0088 m and 0.934 m, respectively. At 0.9 m/s, median slip during the first 200 ms rose monotonically across the five rigid friction settings from 3.0 to 44.9 mm as μ fell. Full-trial motion success was non-monotone, with no successes at μ=0.11 and seven at μ=0.055. The sample thus supports a slip increase without supporting a monotone success boundary.

For the 0.9 m/s cases on yielding terrain, a more compliant support could prevent the next lift entirely. None of the 24 trials in the most severe single yield condition reached the subsequent lift, in contrast to all 24 in the 85 N condition. The original controller attracted an ungrounded stance foot towards a center height of 18 mm. With a nominal spherical radius of 22 mm, the position term points upward before re-contact if settlement exceeds 4 mm and the foot center has passed below that target. The term also appeared in successful trials. We isolated this effect by changing the search, load-ramp retention and response to slip independently.

### Mechanical adaptation depends on observation authority

On eight parents excluded from the mechanical selection procedure, the chosen combination of bounded downward search and traction response changed strict success from 35/96 to 59/96. There were 25 gains and one new failure. All eight parents improved when averaged over the twelve surface settings. The paired parent-resampling interval for the 25.0 percentage-point change was [18.75, 31.25]. Each of the five new passes in the 65 N condition reached the imposed lower stop. The controller did not recover the two stronger yielding or the combined conditions.

A separate factorial comparison used 16 new parents and twelve surfaces with identical inputs to both mechanical controllers within each observation contract. Strict success increased from 68/192 to 107/192 under full feedback and from 61/192 to 68/192 under the restricted estimator. The latter comparison contained 32 gains and 25 new failures. The estimated difference between the two gains was −16.67 percentage points with a descriptive parent-level interval of [−28.13, −5.73]. This interaction motivates explicit reporting of the observation contract.

### Which instant does the force estimate describe?

A 0.9 m/s learned load estimate preserved the motion criterion in 23/24 trials. None satisfied the original true support test at every lift. In a separate interval-residual condition, the median normal-force RMSE was 2.61 N against the preceding interval mean and 20.00 N against the instantaneous pre-command measurement. These figures compare different clocks and post-processing stages. With the current accelerometer innovation and additional margins, strict 0.9 m/s success improved from 2/24 to 24/24 in development, then from 0/8 to 6/8 at additional starting states. Neither estimator completed the 1.2 m/s confirmation. On the 16 subsequent hard-floor parents, strict success was 12/16 with the three adjustments enabled and 0/16 when the additional correction was aged by one controller tick. This result depends on ideal synchronized inertial data. A delayed or noisy sensor requires separate validation.

### How much can the new observation change?

In the first intervention bank, only 28 of 40 parent histories met the common information requirement. The low-rate trigger could miss a contact entirely between updates and yield an apparent old packet recorded after the ground had already affected the motion. The revised one-bit contact latch restored 40/40 aligned histories. We retained 2,592 verified branch outcomes and performed 512 additional simulations including the clock and identity checks. The corrected bank has 2,880 distinct evaluated trajectories across 40 parents, four hidden surfaces, three initial actions and six continuations.

|Decision access in the finite table|Strict successes / 160|Mean utility|
|---|---:|---:|
|Original, unmodified action|99|0.57771|
|Best common fixed pair chosen after scoring|106|0.61957|
|Parent-specific fixed pair|117|0.68177|
|Parent known, surface revealed after probing|118|0.68931|
|Parent and surface known before probing|118|0.69037|

The two oracle columns are optimized independently for each endpoint. Revealing the surface after the initial action added only one strict success over the parent-specific fixed optimum. The 42 parent–surface cells with no passing continuation included 13 yield-only and 29 combined cells. A larger perception model with an unchanged action set cannot rescue those cells. These observations are conditional on this simulator, distribution and menu.

### Sparse learning

For each of five randomized two-of-six draws, the training pipeline used 960 labeled positions from the same intervention bank. Evaluation used disjoint parent folds. The model supervised through four transfers reduced mean within-probe utility regret by 8.85% relative to the direct regressor, less than the prespecified 10% target. The nearest-neighbor baseline had lower regret. Across draws, the original action passed 99/160 cases, the training-selected fixed policy averaged 102/160 and the multi-step corrected policy averaged 90.2/160. Its mean utility difference from the direct corrected policy was +0.00258 with a descriptive interval [−0.01888, +0.02383]. These results do not establish that a stronger predictor improved event-level decisions.

### Where is the recoverable loss?

The original online test used 24 additional moving parents, four surfaces per parent and sixteen matched treatments, giving 1,536 executions. The controller using feedback passed 62/96 cases, equal to the protected reference, gaining four cases and losing four. The fixed action passed 64/96. The policy corrected with a multi-step model passed 61/96 and the direct-value correction passed 62/96. Their difference was −1.04 percentage points, with a descriptive parent-level interval of [−6.25, 4.17].

The utility interaction with newly available information was +0.000002 for increased loading and −0.00964 for the tangential request. The corresponding net differences relative to natural loading with fresh evidence were −0.02837 and −0.00862. All four intervals included zero. Screening and feedback shared the same proposal history in all 96 cases. Feedback produced eleven distinct command sequences, including seven that met the timing criterion. No strict outcomes changed relative to screening. A bootstrap distribution with all paired differences zero is uninformative about rare gains outside this sample.

We verified 724 unique full-window action trajectories and obtained 1,004 previously absent continuations with 24 additional replay checks. For nine methods, every observed pre-contact action was constant across the four surfaces of its parent and the assigned outcome had the matching physical command hash. The complete table accounts for the 34 failures of the joint controller as follows.

|Loss term in 96 trials|Count|Diagnostic interpretation|
|---|---:|---|
|Failure of every action pair|26|Nine yielding-only cells and seventeen combined cells|
|Additional value of knowing the ground before the probe|0|No further success under the supplied action table|
|Early action shortfall with perfect continuation|4|A different early choice is needed to recover these cases in aggregate|
|Opportunity after the executed early action|4|Two flagged and two unflagged by the original screen|

The [decomposition](../../../../results/terrain_memory/p14/round-20261226/z2/gap.json) uses realized commands and is specific to the original dynamics. With the larger recovery menu, the best common setting in development rose from 106 to 125 strict successes per 160 cells. A separate setting for each parent yielded 142, and giving the ground state to the post-contact selector yielded 144. The difference of two fell below the required four, even though the continuous utility gap was 0.01427. We did not train a second selector on that table.

### Did the intervention change the contact?

The original load-tracking weight changed the target command before the final packet in 88/96 cases but produced only a 0.031 N median increase of the actual mean normal force over the first 6 ms. With the same menu and delay, a bounded direct normal force request increased the median by 5.19 N and reached at least 1 N in 76/96 cases. The proposed balanced vertical redistribution was available in only 11/256 trials across two cohorts. The opposed horizontal alternatives were each available in 45/256.

With nominal continuation, the direct normal stimulus changed strict performance from 62 to 59 successes in 96 cells. The unperturbed observation already separated both binary surface attributes in 96/96 cases at 2 ms after the ideal contact trigger. Predicting the continuous yield onset remained difficult. With the treatment, the average absolute error at 6 ms was 7.67 N compared with 7.44 N under nominal loading. Distinguishing a simulated surface class was insufficient to establish useful active identification.

### Sparse labels and a second opportunity

Five seeds were tested at one, two, three and all six observed continuations per preparation. The corrected multi-step policies averaged 95.4, 90.2, 94.4 and 98.6 successes per 160 cases. Corresponding fixed alternatives selected from the training outcomes achieved 100.2, 102.0, 102.8 and 106.0. At complete observation, the corrected and importance-weighted estimators agreed exactly on the selected actions. Eliminating the sampling error did not eliminate the generalization gap.

On 48 separate moving parents with restricted feedback, we verified 3,456 paths through a three-by-three-by-two physical tree. Of 1,728 nominal second-swing comparisons, 1,164 reached a distinct swing slot and changed an actual target. The default controller passed 120/192. The best common program reached 124, the parent-specific fixed program 143, a surface-aware response 144 and the surface-aware choice before loading 146. The measured opportunity fell below the prespecified requirement. The five planned fitting jobs were therefore skipped. We report no learned result for this sequential branch. The approval of a new optimization protocol must not be inferred from the behavior of a different event policy.

### The trade-off between release eligibility and continued motion

A learned rejection criterion was trained on 640 trajectories from 16 parents and evaluated after controller selection on separate simulated starts. On 16 parents with twelve original-width surfaces each, adding the rejection criterion to mechanical feedback increased strict success from 90 to 102/192. Twenty cases were recovered and eight were lost. The paired interval for the 6.25 percentage-point change was [−1.04, 16.15]. Wrong liftoffs fell from 35/5,242 to 6/5,168. Motion completion decreased from 113 to 108 and joint-limit terminations increased from 56 to 67. The wider, braking test gave 43 versus 41 strict passes in 96, and delaying actuation by 2 ms gave 22 versus 18 in 24. The eight 60 s motions had six strict passes in each arm.

A separate bandwidth study retained a different gait geometry and no learned veto. At 1.2 m/s, 20 of 24 initial trials passed with an ideal 5 kHz endpoint difference. The rate-matched 2.5 kHz and 1 kHz conditions gave 6 and 0. Repeating at 5 kHz on another group gave 18/24 on the hard surface, 0/24 with one extra command tick and 1/8 under 60 s transfers with turns and speed changes. We retain 0.9 m/s as the principal simulation command.

### The contact convention can dominate the apparent recovery gap

On the 96 yielding cells of the 48-parent table, the fixed default policy passed 27 cases with geometric updates, 26 with a lagged boundary rate, and 92 with the simultaneous rate. The change from 27 to 92 consisted of 65 gains and no losses. The descriptive parent-resampling interval for the difference was [56.25, 78.13] percentage points. Excluding the parent used to propose the check left 27 versus 90 of 94. In the coupled setting 57 cases reached the lower stop and three emitted a liftoff that violated the independent load criterion. All 336 identity checks reproduced their reference command sequences.

We counted a discrepancy when the normal load before a control request was below 1 N and the previous 2 ms mean exceeded 15 N. In the first 120 ms following each original event, imposing the same commands in all models gave 2,634 discrepancies for the original geometry, 2,562 with the lagged rate and 208 with the simultaneous rate in 5,760 sampled instants. The instants are serially correlated. This quantity measures sensitivity across repeated samples within the same trajectory.

The policy-free implementation reproduced all 192 coarse-grid reference histories. All 576 refinement trials retained the prescribed 120 ms interval. For the 0.20 ms step against a 0.05 ms numerical reference, the median across windows of the time-averaged absolute instantaneous force difference was 70.67 N under the original convention and 4.87 N under the coupled convention. Using the 2 ms interval means instead gave 5.80 and 2.21 N. This sensitivity affects the interpretation of any release rule using three instantaneous samples. The change is a simulator effect. It provides no evidence of improved control or validated physical soil behavior.

### Repeating the online intervention across contact implementations

The same controllers, model files and initial states were evaluated under the simultaneous contact convention. The 768 executions on non-yielding surfaces were reused after 24 rotating identity checks. The treatment affected 768 other assignments. A serialization failure occurred on six initially completed groups. All 192 saved physical streams matched their recovery runs, which supplied missing decision metadata. We report the recovered timing separately from the original simulation convention.

|Implementation, denominator 96|Protected reference|Training-selected fixed pair|Direct correction|Multi-step correction|Screen|Feedback|
|---|---:|---:|---:|---:|---:|---:|
|Geometric update|62|64|62|61|62|62|
|Simultaneous rate|89|94|92|90|88|88|

The estimated interaction of tangential excitation with access to new measurements was 0.0470 [−0.0079, 0.1099] under simultaneous contact. The net difference relative to passive preparation with fresh information was 0.0388 [−0.0185, 0.1032]. Neither interval excludes zero. Nine paired command streams differed between feedback and screening and six met the timing criterion. Their strict outcomes remained identical. In the ordinary software window, three decisions missed the computation budget and four were precluded by an earlier support release. These two mechanisms have distinct remedies.

Against the training-selected fixed action, feedback gained one and lost seven cases, a change of −6.25 percentage points [−11.46, −1.04] under parent resampling. Only eight parents contributed nonzero paired differences. An exact two-sided sign-flip sensitivity analysis under exchangeability gave 18/256. This illustrates the uncertainty of inference on few discordant parents. On 90 paired completions the parent-averaged change was +2.23 J/m of absolute mechanical work, +1.41 mm/m in summed contact-point travel and +0.00935 m/s in velocity RMSE. We cannot support a net controller improvement.

### Estimator and mechanical interventions under matched sensing

The restricted factorial design included an inertial baseline, continuous toe search and shear adaptation, a learned veto, and both interventions. We repeated the yielding conditions under the alternate contact solver. Eight cases exceeded the prespecified numerical residual. We retained the original table and performed a second analysis using a tighter inner solve only where the residual exceeded the original tolerance. The eight affected commands first diverged one tick after the first numerical exceedance. All eight binary endpoints and all 24 unaffected checks were unchanged.

|Cohort and surface convention|Baseline|Mechanical adaptation|Veto alone|Both|
|---|---:|---:|---:|---:|
|Original width, geometric / 192|56|90|65|102|
|Original width, simultaneous / 192|100|134|114|155|
|Wider patch with deceleration, geometric / 96|27|43|29|41|
|Wider patch with deceleration, simultaneous / 96|45|68|50|66|

On original-width surfaces with simultaneous contact, adding the veto to mechanical adaptation gained 26 and lost five, a change of +10.94 percentage points [2.08, 23.44]. It reduced the recorded incorrect liftoff count from 39 to 11 while motion completion declined from 166 to 165. On wider patches with braking there were eight gains and ten losses. Mechanical and estimation interventions remain meaningful candidates to compare at fixed sensing authority. Neither intervention tests the value of changing a learned action based on new information.

### Additional moving entries with the restricted estimator

We acquired 24 new physical start states excluded from estimation, action selection and policy fitting. All four ground conditions were reached in the fixed-controller tests. With simultaneous rate coupling and a peak target of 0.9 m/s, the baseline, mechanical adaptation alone, veto alone and both interventions passed 80, 79, 83 and 90 of 96 cases. The combination gained 14 and lost four relative to the baseline. The parent-level interval for the 10.42 percentage-point difference was [1.04, 19.79]. Fourteen parents had nonzero paired sums and the two-sided sign-flip sensitivity value was 0.0752. Relative to mechanical adaptation alone, there were eleven gains and no losses across eight parents with nonzero sums. These comparisons are exploratory and unadjusted.

Both of the latter controllers completed 94 motions. Recorded incorrect liftoffs fell from 16/2,683 to 4/2,679 with the veto. Compared with the baseline, the combined program used an additional 1.16 J/m of absolute mechanical work and reduced aggregate foot travel by 5.66 mm/m on 85 paired completions. Velocity RMSE increased by 0.00555 m/s. With an extra 2 ms command hold, the combination passed 70/96 against 54/96 for the baseline, also registering more incorrect liftoffs. With a 0.5 m/s target it passed 96/96 against 93/96. A lower requested speed changes the task.

The 1,728 new physical branches reproduced all control prefixes. There were 790 legal next-swing opportunities out of 864 nominal comparisons. The best single setting achieved 90/96 strict passes. A separate fixed program selected retrospectively for each parent achieved 96/96, leaving no additional strict-success gap for an ideal surface observation. The average additional utility ceiling was 0.00131. This result constrains the test distribution and action set. The parent-specific optimum has access to the full outcome table and is not a deployed policy.

Although the 212 moving states acquired across the present studies had distinct integration-state hashes, their forward speed had a standard deviation of only 0.00157 m/s. This narrow approach distribution and the absence of calibrated terrain measurements limit transfer claims.
