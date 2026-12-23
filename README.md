# MCP-RL

研究四足机器人如何在持续运动中，把载荷转给尚未完全了解的新支撑，并在失效前保留可执行的恢复方案。

**2026-12-23 · P14 可恢复载荷转移与世界模型强化学习**　[当前运行状态](docs/CURRENT_STATE.md) · [开发约定](AGENTS.md) · [IROS 问题与创新](docs/research/IROS.md)

- [完整设计与数学推导](docs/research/20261223-p14/DESIGN.md) · [带图快照](docs/research/20261223-p14/design.html)
- [00–29 实验矩阵](docs/research/20261223-p14/matrix.xlsx) · [结构化登记](experiments/terrain_memory/p14/plan.json)
- [运行、版本与验证记录](results/terrain_memory/p14/README.md) · [P13 最终状态](results/terrain_memory/p13/20261223-close.md)
- [前期研究索引](results/terrain_memory/p12/history.md) · [长期材料研究](docs/TERRAIN_MEMORY_PLAN.md) · [历史使用说明](https://github.com/kaiwen123-yang/MCP-RL/blob/37ffdb256152b81c90bbc7c0259368c3cb83881b/README.md) · [Release](https://github.com/kaiwen123-yang/MCP-RL/releases)

所有新实验均为仿真。先验证连续运行与实际动作权限，再对同一状态下的可观察信息、可恢复期限与执行后果进行比较。此前 76 ms 的单次启停实验和 S7 直接关节策略作为独立参照。历史发布以各自固定提交为准。
