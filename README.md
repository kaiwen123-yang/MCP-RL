# MCP-RL

四足机器人怎样在连续行走中感知新支撑，在仍然来得及恢复时改变后续动作？

**2026-12-24　P14 进入 06。** [当前状态](docs/CURRENT_STATE.md) · [开发约定](AGENTS.md) · [三项创新](docs/research/IROS.md) · [执行交接](results/terrain_memory/p14/README.md)

- [06–29 算法与计划](docs/research/20261224-p14/README.md) · [完整推导](docs/research/20261224-p14/review.pdf) · [导航版](docs/research/20261224-p14/review.html)
- [实验矩阵与资源预算](docs/research/20261224-p14/matrix.xlsx) · [结构化计划](experiments/terrain_memory/p14/plan.json)
- [01–05 的实测与反例](results/terrain_memory/p14/20261224-pilots.md) · [原始发布](https://github.com/kaiwen123-yang/MCP-RL/releases) · [早期研究](results/terrain_memory/p12/history.md) · [长期材料主线](docs/TERRAIN_MEMORY_PLAN.md)

先执行 06-S 和 06-C1 的 240 条仿真，检验不同地面是否需要不同动作，以及读数的时间错位会不会引起错误判断。
