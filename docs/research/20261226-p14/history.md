# 从最初的控制与学习共同设计到 P14-M

2026-12-26 北京时间。审查截点 [4c553776](https://github.com/kaiwen123-yang/MCP-RL/commit/4c55377615febdfd0124dfaef0b69d3be870a484)。以原始代码、任务票据、核验回执和实验记录为准。沿革按当时的任务定义分段，不能把不同分母连成一条学习曲线。

[本轮执行与三项假设](README.md) · [340 个 Release 逐项表](releases.csv) · [分支及标签对应版本](refs.tsv) · [Git 对象复核](git-audit.json) · [逐日提交与结果入口](days.csv) · [抽查的发布文件](samples.csv) · [各批任务和上传核销](queues.csv) · [9413 纠正、训练日志和中断追溯](legacy/README.md)

## 什么证据实际读到了

- 从 [5e5da1f2](https://github.com/kaiwen123-yang/MCP-RL/commit/5e5da1f20dc30a0cd25c5c7e1f2f4a764ffee018) 到截点，main 有 10,890 个可达提交。21 个分支和 340 个标签去重后有 10,938 个提交、87,056 个树和 36,701 个文件对象。按 Git 对象头与解压正文重算了全部 134,695 个对象的 ID，错误 0。文件对象正文共 19,618,368,517 字节。截点 20,373 个路径，其中 results 下 16,563 个。按路径读取文本、结果字段和源码结构，再针对控制、统计、日志、发布和机理回查。逐字节校验不代表对每行代码都做了语义评审。
- 发布页列表内嵌附件会漏掉部分占位。对 340 个版本分别请求按页列出的附件。48,677 个已上传，6,653,620,518,428 字节，46,519 个不同的 SHA-256。另有 565 个 starter，不计为上传。D57 统一服务 6,748 份完成回执的 7,048 个附件都匹配编号、名称、大小、状态和摘要。其余历史附件只查清单及选取的原件，未下载数 TB 的数据。重名和同哈希都不足以单独判断可删除。
- 6,803 张 P04-dev 票据中，6,748 张成功且都已签收，52 张以非零状态结束，3 张旧 P13L1 标记运行但进程与属主均已消失。三张仅有中断进度，不能算为完成。P13L2 另有恢复批次。保留旧身份，不重置原调度器。各版本和分母见表。
- 部分历史 README 是启动时记录，后来的签收和修正覆盖当时的推测。历史材料可供复现，不能直接作为现行部署指令。

## 极早期，先有学习问题，后有四足材料问题

|时间和证据|观察与反例|今天要避免的误判|
|---|---|---|
|10 月 13–14 日 [原点](https://github.com/kaiwen123-yang/MCP-RL/tree/5e5da1f20dc30a0cd25c5c7e1f2f4a764ffee018)、[直接近邻](../../direct-neighbor-verdict-2026-10-14.md)|最初 100 篇文献，比较终端价值、分层 MPC、动作优化、执行响应共同学习。双 QP 和一般联合训练已有先例。|把预测、规划、RL 接起来，仍要找独立的研究增量。|
|10 月 15–17 日 [小试](../../learning-pilot-report-2026-10-15.md)、[解析实现](../../ppo-realization-report-2026-10-16.md)、[交接](../../CURRENT_STATE_HISTORY_2026-10-17.md)|小系统三种子联合组成本 0.03580，高于经典反馈 0.03158。解析中点接近 PPO，12 个无训练短闭环均值改善但 4 个更差。MATLAB、Simulink 和梯度检查解决的是接口问题。|保留解析方案，单列梯度、动作改变与闭环胜负。|
|10 月 19–21 日 [二维及服务器小试](../../server-pilot-results-2026-10-19.md)、[整程复核](../../CURRENT_STATE_HISTORY_2026-10-21.md)|二维共同设计比均匀采样成本高约 25%，0/24 完整成功。Go2 三组都 9/9，辅助学习比普通 PPO 慢约 6.27%。整程规划修复可以不改权重。|区分控制修复与学习收益。后续选择同一地块被前足、后足和返程反复加载的材料记忆问题。|
|10 月 22 日 [TM01 R1](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/tm01-r1-evidence-20261022)|固定 1.3、2、2.4 Hz 和自适应各 50 条，依次 0、8、28、22 成功。自适应未胜最强固定频率。抽查的源包含 102 个条目。|自适应策略必须和调好的固定策略比较。|
|10 月 23 日 [TM02 R2](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/tm02-r2-evidence-20261023)、[多历史](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/tm02-multihistory-evidence-20261023)、[记忆](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/tm02-memory-study-evidence-20261023)|理想材料多历史留出误差中位约 0.378→0.050 MPa。噪声恢复时间仍偏，部分族退化。抽查理想、噪声两套势函数参数及三份校验表。|辨认材料种类不等于能利用同一材料内的加载历史。|
|10 月 23–24 日 [S0](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/tm-s0-contact-oracle-evidence-20261023)、[S1](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/tm-s1-go2-contact-evidence-20261024)|S0 为受约束双压头，72×12×7=6,048 次，能分解预测收益。S1 才转为自由整机 85 次执行。后续控制修复 36/60，接触过渡 8/30。|必须分清试件、本体与自由运动，也要分清走完和真正接触。|
|10 月 25–29 日 [R8](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/tm-s1-go2-wb-support-r8)、[R11](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/tm-s1-go2-material-continuation-r11)|R4–R7 多次在启动和支撑失败。R8 冻结控制器在指定硬地 9/9 与 3/3 长程通过。R9–R11 加材料后接连失效，R11 原表的一个 passed 亦失效。|平地稳定只是一条入场资格，欠承载与未知牵引单独检验。|

## R12 和 W 阶段

参见 [10 月到 W56 逐轮表](../../S1_HISTORY_REVIEW_20261122.md)、[W57](../../S1_W57_REVIEW_20261123.md)、[W58](../../S1_W58_REVIEW_20261126.md)、[W59](../20261128-w59-review/README.md)、[W61](../20261130-w61-review/README.md)、[W62](../20261203-w62-review/README.md)、[W63](../20261203-w63-reorientation/experiment_audit.md)。

|阶段|当时取得的能力和限制|
|---|---|
|R12、W34–37|PANN 与 PPO 接入，合法去程很少。绕行不能计作材料往返，接触次数少会让训练看不到目标变量。|
|W38–44|扩展双流，W41 每流 11,665 条、45 次更新。W42 有无跌倒却几乎不动的反例，W44 评测在上材料前倒下。|
|W45–54|冻结 Actor，分别查支撑、预测、摆腿和执行。站着跑满、技术中断、未入场、物理失败属于不同结局。W54 九个 E30 未通过。|
|W55–56|r55、r60 在指定两例获得 E600 合法材料往返，r58 中断保留。低速指定路线的稳定仿真基线成立。|
|W57–60|解开步态、材料、训练与回放，保留 G0/M1、真实 PPO 更新与回归控制器。缺同预算全对照，材料记忆因果收益未证。|
|W61–63|建立租约、材料与控制拆解、足迹机会核对。跨足时钟、短暂卸载和返程代价有纠错记录，早期固定与 MPPI 成功率未对齐。|

## 从 P01 到 M，瓶颈怎样移动

[各期原始表入口](../../../results/terrain_memory/p12/history.md) · [原生与训练口径](../20261212-p03/REVIEW.md) · [分层策略复核](../../../results/terrain_memory/p12/README.md) · [P13L](../../../results/terrain_memory/p13/20261222-paired-twelve.md)

|阶段|最影响后续设计的证据|
|---|---|
|P01–02|能改变落点与时序，能遇到同地块。历史 64 轨迹按物理步纠正包序时间后有 1,266 个返程落脚，原阈值命中仍零。按材料重新加权后功耗增益可以变号。|
|P03–04|慢恢复有可测短时差别，动作排序缺稳健反转。428 个登记位置实发 372，双场景 888 次试求全超时。感知和动作必须对上落脚时刻。|
|P05–06|70/72 父入场，276/280 分支通过，但短停末段静止 0/140。P06 走满 23,038/23,040，严格合格仅 2,991。静止、走满、复步须分开。|
|P07–08|学习门 126/126 都等，不同菜单有同命令。另有 782 次晚跌前首秒换支已经成功，评价要走到后续换支及恢复。|
|P09–11H|P09 理想反馈能改 4,735 次，真实延迟臂零次。P10 可用回传 694 次，实修仍零。P11/H 两三路能改变实发，整链 20 ms 内仍零。|
|P12|F、N、C、M 分别签收 494、160、66、179 项。C 确认四臂都 91/96。M 分解策略和普通 PPO 均 174/192。可解释的建模不自动产生可利用信息。|
|P13R1、C|首个合法决策时刻纠偏后，64 留出父，14 臂均 232/256，分解相对直接效用 −0.000746，95% 区间 [−0.001923,+0.000055]。C 反馈 91/96、阻断回传 92/96，有 1,954 次修正，完整 20 ms 内零次。|
|P13L、D|训练面板与原生三项检验分开。D 的 494 作业全部完成，含 480 张面板。1024 轮宽组 both 相对参考持续率 约 +0.790 个百分点，区间 [−1.415,+2.986]；窄组约 −1.120 个百分点，区间 [−7.335,+4.948]，取 phase_vs_reference 而非三因素对比，不据此扩展。保留 9413 跨臂、短停、能耗与滑移反例。[原件](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-13094c84189d)|
|P14-01–05|[1,920 条路径](../../../results/terrain_memory/p14/20261224-pilots.md)，局部分叉 1,824 条，完成率饱和。05 输出改变 0/288。改变加载不等于获得了有用的新信息。|
|P14-06|[456 次尝试](../../../results/terrain_memory/p14/closeout-06/README.md)，429 条完整。S 仅 2/12 反转，C1 无误报亦无命中。C3 三父 27 条求解中断，144 对无实际改写。|
|06.2、M|[K、L、J 与 M](../../../results/terrain_memory/p14/062-velocity/README.md)。旧控制 0.9 和 1.2 m/s 失败，缩短摆腿没解决。J 依约跳过 455 个条件节点。M 采用新结构和仿真真值，旧、新起点分别 96 条及长程 16 条通过，48 条对照另列。新起点每速只有 8 个独立父。不能把 M 当作原 K 翻案。|

## 对照录像与日志

- [R1 固定 2 Hz](https://github.com/kaiwen123-yang/MCP-RL/releases/download/tm01-r1-evidence-20261022/TM01-R1-fixed-2p0-seed-000.mp4) 和 [2.4 Hz](https://github.com/kaiwen123-yang/MCP-RL/releases/download/tm01-r1-evidence-20261022/TM01-R1-fixed-2p4-seed-002.mp4) 为不同种子。约 32.27、32.97 秒可见大角度翻倒，存在外扰。两例不能估计谁更好。
- [S0](https://github.com/kaiwen123-yang/MCP-RL/releases/download/tm-s0-contact-oracle-evidence-20261023/complete-task-gamma0025.mp4) 约 7.16 秒，两个位置的脉冲和恢复可分辨。[S1 C2](https://github.com/kaiwen123-yang/MCP-RL/releases/download/tm-s1-go2-contact-evidence-20261024/kv_soft-C2-seed-0.mp4) 约 2.97 秒已失稳，画面未进色块。[C3](https://github.com/kaiwen123-yang/MCP-RL/releases/download/tm-s1-go2-contact-evidence-20261024/kv_soft-C3-seed-0.mp4) 7.67 秒在色块上，20.70 秒已到转向。统计按轨迹和终止码。
- [K/M 同起点](https://github.com/kaiwen123-yang/MCP-RL/releases/download/p14-062-m-speed-20261224/matched-09.mp4) 中 2.44 秒速度约 0.74/0.77 m/s，2.84 秒约 0.55/0.85 m/s，高度约 0.171/0.299 m。K 在 2.888 秒终止，之后画面定格。触地后未持续接管支撑，不能只靠一帧认定根因。
- [M 60 秒](https://github.com/kaiwen123-yang/MCP-RL/releases/download/p14-062-m-speed-20261224/continuous-12.mp4) 在 12.24、36.80、48.40 秒都能看到目标约 0.48–0.49 m/s，随后再加速。它检验峰值 1.2 m/s 的变速路线，未检验持续 60 秒恒速。旧、新视频均为轨迹回放。

论文首先要解释**同样的动作能力下，何时能多知道一点，何时这点信息真能改变运动，以及改变后能否留出下一步**。长期保留同一地块跨足、返程与材料恢复，不把跨材料外推、真机与跨平台提前写成结果。

## W62 补充恢复工具

[W62-recovery-02.zip 对应发布](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/w62-recovery-20261226) 在上述基准截点后出现。直接回读 13,557,133 字节，SHA-256 为 7550611fd84184b8370fc8aadb04b05e6d8d03e68fd7239e5b5067fbcd587707。内部 317 个条目的 CRC 均通过，含 313 份压缩索引、说明、恢复代码和两份 JSON。按公开说明该工具使用原有分卷。本次只核验工具包，未额外提取其所指的 89.8 GB 历史原件，也未在服务器或本机重建副本。
