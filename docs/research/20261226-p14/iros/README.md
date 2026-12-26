# When Can Contact Feedback Improve Quadruped Support Transfer?

Research manuscript in preparation for IROS. The evidence is from simulation. The three intended contributions remain research questions. The present experiments support a methods and diagnostics paper draft, with the main algorithmic claims still open.

[Methods and derivations](methods.md) · [Results](results.md) · [Discussion and limits](discussion.md) · [Literature records](references.bib) · [Experiment-level evidence](../../../../results/terrain_memory/p14/round-20261226/README.md) · [Design and next experiments in Chinese](../next.md)

## Working abstract

A quadruped can detect a change in surface mechanics yet lack a timely action that improves the next support transfer. We estimate this gap by replaying physical alternatives from identical moving states in a Go2 simulator. An intervention table separates the value of knowing the surface from the effects of loading, changing the continuation, and modifying a whole-body command. On 96 matched cases with protected low-level feedback, the joint policy and the reference each met a strict locomotion endpoint in 62 cases. Of the 34 failures, 26 had no successful action pair and only four could be recovered by changing the continuation alone. A separate test with restricted sensing revealed sensitivity to the numerical treatment of yielding contact. Accounting for the retreat velocity within each physics step changed the same controller’s success from 27 to 92 of 96 yielding cases. Imposing identical motor targets and refining the time step identified large differences between instantaneous force readings and interval impulses. Under matched contact mechanics and restricted sensing, mechanical adaptation and a learned veto improved outcomes in one development group but the veto lost its incremental benefit on a wider patch with braking. These results motivate testing information value, available recovery actions and contact-model sensitivity together before attributing motion improvements to a learned controller.

## Evidence map

|Question|Decisive matched comparison|Current interpretation|
|---|---|---|
|A. Loading and traction information|Natural and active preparation crossed with new and masked observations|Effective normal loading was measurable. Neither online implementation established positive net task value from active information.|
|B. Multi-step models corrected by physical branches|Direct, single-transfer, multi-transfer, importance and fixed controls|Better ranking relative to one direct predictor did not transfer to superiority over all simple controls. The second learning gate stayed closed.|
|C. Executability and recovery feedback|Same proposal, same preview cost, screening versus directional return|Some actual targets changed. No strict increment over screening was observed in either of the two model implementations.|
|Scope and validity|Matched controllers, matched ground conventions, replayed commands and refined integrator|Force timing and model choice changed the apparent difficulty substantially. The material law has no experimental calibration.|

## Reading the draft

All counts are development evidence. A source-controlled protocol indicates when a contrast was defined. It does not confer independence on reused initial states. The controller arms that receive full body state and ground-truth loads must remain separate from those that rely on simulated proprioceptive estimates. The additional 24-parent comparison found a controller gain over the sensing baseline, but zero further strict-success opportunity from perfect surface information after parent-wise optimization. The paper needs calibrated force data, a frozen out-of-sample protocol, cost-matched online baselines and demonstrated incremental controller value before a positive joint-algorithm submission.
