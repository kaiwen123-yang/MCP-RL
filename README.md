# MCP-RL

<!-- P14 live -->
**2026-12-26 北京 · 联合算法已运行，P4 扩展恢复选择**　24 个新父的 Z 联合方案严格通过 62/96，原 M 同为 62/96，训练选定固定方案 64/96。回传相对仅筛无净救回。P3 事后上限 117→118。P4 复用原 40 父对齐结果，先验证扩动作是否增加可救回与可辨空间。X2 继续验证受限控制。 [研究方案与版本](docs/research/20261226-p14/README.md)
<!-- end live -->

**2026-12-26 北京 · N 阶段已授权，执行以最新状态为准。** [当前进度](docs/CURRENT_STATE.md) · [全历史与 Release](docs/research/20261226-p14/history.md) · [推导与实验图](docs/research/20261226-p14/README.md) · [近期近邻](docs/research/20261226-p14/literature.md)

## 截至 M 的硬地基础

四足机器人如何在连续快速运动中，发现新支撑还能承多少重量、提供多少牵引力，并赶在动作无法撤回前保留恢复选择？

**2026-12-24 北京 · P14-06 已结项。** 456 条尝试，429 条完整，27 条限载求解中断。06.2 的 K 先导未通过高速门槛，J 已正确结项，L 短摆腿未解决高速失稳。独立新控制器 [M 硬地仿真 208 条主试验通过](results/terrain_memory/p14/062-velocity/README.md)。尚未验证实机或未知地面。

- [当前状态](docs/CURRENT_STATE.md) · [开发约定](AGENTS.md) · [研究问题与三项创新](docs/research/IROS.md)
- [算法推导](docs/research/20261224-p14/after-06/README.md) · [实验矩阵及后续 07–29](docs/research/20261224-p14/after-06/experiments.md) · [近期文献](docs/research/20261224-p14/after-06/literature.md)
- [06 结项与原始记录](results/terrain_memory/p14/closeout-06/README.md) · [运行交接](results/terrain_memory/p14/README.md) · [01–05 先导](results/terrain_memory/p14/20261224-pilots.md) · [原始发布](https://github.com/kaiwen123-yang/MCP-RL/releases)
- [实验版本索引](experiments/terrain_memory/p14/README.md) · [历史计划和工作簿](docs/research/20261224-p14/README.md) · [早期材料研究](docs/TERRAIN_MEMORY_PLAN.md)
