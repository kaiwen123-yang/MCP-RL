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
