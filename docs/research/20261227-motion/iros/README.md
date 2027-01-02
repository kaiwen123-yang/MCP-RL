# When Can Contact Information Improve Support Transfer in Blind Quadruped Locomotion?

> 2027-01-02 · [T9 运行交接](../../20270102-t9/handoff.md)为最新开发进展。电子稿未使用尚未结项的结果。

> 2027-01-02 · [R9 全量复审](../../20270102-audit/README.md)与[后续验证方案](../../20270102-audit/plan.md)为开发证据。本目录论文仍按原 D4 截点阅读，尚未形成三个机制的正式联合结论。

[New development protocol](../../20261228-j8/README.md) · J8 tests later outcome supervision and repeated decisions. The earlier manuscript keeps its original evidence cutoff.

> 以下论文有各自证据截点。本次审查没有改写论文或开放正式留出。 [12 月 28 日审查](../../20261228-review/README.md) · [20 页 PDF](../../20261228-review/review.pdf) · [27 批回执](../../20261228-review/lanes.csv) · [配对结果](../../20261228-review/pairs.csv)

[English working manuscript](paper.md) · [Paginated research PDF](paper.pdf) · [Earlier technical derivations](../../20261226-p14/iros/methods.md) · [Evidence by batch](../../../../results/terrain_memory/p14/motion-20261227/README.md) · [Prior comparison tables](../../../../results/terrain_memory/p14/contact-20261226/walk.md)

The eight-page working draft covers the verified timing, training-distribution and termination evidence through D4. Figures use the measured W2 speed strata and recorded foot loads. The new event interventions are described as protocols. The draft does not claim that A, B and C have each met their confirmation criteria. It has no submission status.

The figure sources and two-column rendering are in [build_paper.py](../../../../scripts/p14/build_paper.py) and [paper.css](../../../../scripts/p14/paper.css). The PDF is a reading copy with clickable sources. It is not a camera-ready conference template. The working source can be revised directly in Markdown. Refer to the [IROS site](https://2027.ieee-iros.org/) for current conference instructions.

## December 28 evidence update

The [matched training-tree audit](../joint-audit.md) covers 32 starts per controller, with four simulated surfaces, three initial actions and six continuations per start. The additional pulse did not split any group of worlds that natural observation left indistinguishable in these two samples. A less restrictive execution screen reduced the number of menus excluding every successful action from 13 to one among 374 solvable U5 menus. Twenty of 37 failed endpoint load checks occurred beyond the fourth transfer. The [recovery audit](../../../../results/terrain_memory/p14/motion-20261227/k8/README.md) also retains the simpler continuous-contact correction. These are development diagnostics. The manuscript and its supplement retain their original evidence cutoffs.

## Evidence needed for an integrated claim

1. Separate the effect of the informative observation from both the physical intervention and the induced wait. Report the net change against natural acquisition as well as the interaction.
2. Demonstrate an improvement in decisions at matched physical outcome budgets over an independently trained direct predictor, simple action baselines and model-free event updates. Count the complete intervention table separately.
3. Compare feedback to the same feasible candidate set with screening only. Distinguish a changed suggestion from a timely change in physical execution. Include harmed trajectories and lost future transfers.
4. Establish movement quality over new routes and longer commitments, with timing and material sensitivities aligned. The available hardware datasets describe different experiments. No new robot deployment is implied.

## Companion methods and evidence

[Supplementary PDF](supplement.pdf) · [Editable source](supplement.md) · [Figures and export](../../../../scripts/p14/build_supplement.py)

The ten supplementary pages cover the E4 fits, the first 80 simulated entries from four development studies and the K5/K6 public recording analysis. Sections S9 and S10 derive the joint update and test how much the recovery penalty could change the actual rule scores. The underlying [C6 comparisons](../../../../results/terrain_memory/p14/motion-20261227/c6/README.md) are a fixed prefix. They give one guarded support-transfer counterexample, the finite observation and ranking bounds, an uncertainty calculation that keeps shared seeds together, and a comparison bound for the original velocity update. U6 and K7 are described as tests. The source tables retain each scope and denominator. Later results belong to the dated [experiment record](../../../../results/terrain_memory/p14/motion-20261227/README.md) until incorporated explicitly.

After loading scripts/p14/env.sh in the development checkout, run `python -B -m p14.build_supplement`. This uses compact tables to draw four vector figures and creates work/study28/supplement.html. The PDF uses A4 print media at 100%, CSS page size, background graphics, no browser headers and the Cambria, Cambria Math and Arial fonts. It is a review copy. The linked code and development records identify the project and require removal or anonymization before any double-blind submission.
