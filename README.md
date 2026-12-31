# MCP-RL

<!-- P14 live -->
**2026-12-31 北京 · P14 06.2 · Q8 已结算，下一轮仅为提案**　计算 c803d63af28f，778/778 项签收。0.9 m/s 长程运动合格，Q8 245/432，P8-later 254，规则 252。转弯专项 124/512，关换脚修正 155。31 条净损失有 26 条来自较容易的转向。困难方向的共同失败和原本能走的路线被干预改坏，须分别解决。三项科学问题不变，尚无稳定联合优势。未开发下一版，未启动新实验，正式留出与实机未开。

[本次联合复审](docs/research/20261231-audit/README.md) · [沿革与公开发布](docs/research/20261231-audit/history.md) · [下一阶段设计](docs/research/20261231-audit/design.md) · [复算和范围](docs/research/20261231-audit/evidence.md) · [Q8 结算与回放](docs/research/20261231-q8/README.md) · [第 18140 号视频](docs/research/20261231-q8/go2-8-detail.mp4) · [原始分卷](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-c803d63af28f)
<!-- end live -->

[早前 32 父审查 PDF](docs/research/20261227-motion/review-zh.pdf) · [06.2 进度逐项核对](docs/research/20261227-motion/phase-map.md) · [英文技术补充，含 E4 与外部记录](docs/research/20261227-motion/iros/supplement.pdf) · [IROS 英文工作稿，证据截止 D4](docs/research/20261227-motion/iros/paper.pdf) · [12 月 27 日逐拍证据，下载 HTML 打开](docs/research/20261227-motion/report-zh.html) · [任务及签收](results/terrain_memory/p14/motion-20261227/README.md) · [近期文献](docs/research/20261227-motion/literature.md)

[12 月 26 日历史复核，11 页 PDF](docs/research/20261226-p14/overview-zh.pdf) · [离线证据索引，下载 HTML 后打开](docs/research/20261226-p14/evidence-zh.html)

研究未知承托和牵引条件下的四足连续运动。机器人要在地面属性不可预知、测量可能迟到、支撑即将不可撤回时，维持速度和方向，同时减少滑移、沉降、错误释放与恢复代价。

[当前状态](docs/CURRENT_STATE.md) · [三项研究问题](docs/research/IROS.md) · [联合训练](docs/research/20261227-motion/B5.md) · [运行与下一步](docs/research/20261227-motion/handoff.md) · [12 月 26 日英文旧稿](docs/research/20261226-p14/iros/README.md) · [开发约定](AGENTS.md)

## 当前阶段与论文证据

P14 仍在 06.2 开发验证。[三项问题和重新检查的顺序](docs/research/20261227-motion/handoff.md)保持不变。先以同一台机器人的速度、承重、实际滑移和终止判断任务，再追查额外测量、预测与反馈各自改变了什么。正式 07–29 没有因完成大量开发试验自动开封。

|先看什么|可核对的资料|
|---|---|
|改时序后能否保持运动|[W2 与 W3 已核验结果](results/terrain_memory/p14/contact-20261226/walk.md) · [同一任务增加执行延迟](results/terrain_memory/p14/motion-20261227/opening/README.md)|
|估计误差能否转为可靠运动|[E4 训练与限幅](results/terrain_memory/p14/motion-20261227/e4/README.md) · [九条 Go2 公开记录](results/terrain_memory/p14/motion-20261227/k6/README.md) · [恢复与预防](docs/research/20261227-motion/K8.md)|
|恢复信号有没有进入决策|[五组训练反例](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p14-u5-view-20261227) · [实际分差与首选](docs/research/20261227-motion/ranking.md) · [B5 联合训练](docs/research/20261227-motion/B5.md)|
|什么任务在进行|[冻结任务与回执](results/terrain_memory/p14/motion-20261227/README.md) · [运行与存储审查](results/terrain_memory/p14/motion-20261227/audit/README.md)|
|最新论文准备与长期路线|[稿件和补充材料](docs/research/20261227-motion/iros/README.md) · [文献](docs/research/20261227-motion/literature.md) · [跨足材料记忆](docs/research/20261227-motion/T5.md)|

## 12 月 26 日及以前的对照

- [接触模型和观测时钟](docs/research/20261226-p14/V2.md)。同一控制器在 96 个屈服场景的严格通过从 27 变为 92，固定原命令、数值步长和额外求解复本表明存在较大的模拟因素。这个差异不计为控制收益。真实材料尚未标定。
- [同权限控制器交叉](docs/research/20261226-p14/V4.md)。0.9 m/s 的普通条带开发组，联立求解下的 S2 参考 100/192，机械反馈与网络否决共同开启 155/192。宽条带减速时，额外否决的增量没有保持。
- [在线学习与执行回传](docs/research/20261226-p14/Z3.md)。受保护底层上的冻结联合策略 88/96，固定动作 94/96。三个研究命题还没有同时取得净收益。固定低层程序、先验完知的上限和学习控制器分别评分。
- [新起点验证](docs/research/20261226-p14/J3.md)。保留了准备、第一次承重与下一摆动三个实际时刻。每个程序遵守执行时间，缺失后续事件仍计入原分母。

## 查阅证据

|要查什么|入口|
|---|---|
|截至 12 月 26 日的开发比较|[原轮结果](results/terrain_memory/p14/round-20261226/README.md) · [发布与核验](results/terrain_memory/p14/audit-20261226/README.md) · [实验清单](experiments/terrain_memory/p14/README.md)|
|从首个提交、R1、R2、S 系列到 W 和 P|[完整沿革与 Release](docs/research/20261226-p14/history.md) · [9413 纠正](docs/research/20261226-p14/legacy/README.md) · [GitHub Releases](https://github.com/kaiwen123-yang/MCP-RL/releases)|
|运动底座|[06 结项](results/terrain_memory/p14/closeout-06/README.md) · [M 硬地](results/terrain_memory/p14/062-velocity/README.md) · [N 和离线估计](results/terrain_memory/p14/n-20261226/README.md)|
|逐日记录与历史设计|[每日工作日志](docs/S1_DAILY_WORKLOG.md) · [原始 07–29 计划](docs/research/20261224-p14/after-06/experiments.md) · [研究范围](docs/RESEARCH_BOUNDARIES.md)|
|原始状态回放|[接触求解](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p14-rate-view-20261226) · [联合得失](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p14-joint-view-20261226) · [机械反馈和承重](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p14-transfer-view-20261226)|

全部运动结果均为仿真。当前优先形成有同权限对照、机制证据和真实边界说明的 IROS 工作稿。T-RO 长线保留跨足记忆、重复加载、可恢复性和独立平台外检。
