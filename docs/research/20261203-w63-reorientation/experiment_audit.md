# W63 纠偏：实验分母、事件时钟、P2 与 E/F 实现独立只读复核

审查仓库：`/workspace/scratch/273b98a619d8/MCP-RL`。审查 HEAD：`c2043b25620a3bb80e28cfa2bc8f9f4a1cecd2d5`。数据截止是已提交 `w63/index.json` 的 **2026-12-03 14:17:32 上海**，并非审查当下 D57 现场。未登录现场、修改仓库或运行项目模块/物理/训练。只读复算脚本为本目录 `recount_w63.py`，机器结果为 `recount_w63.json`。

本文用 `W` 简写 `results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63`，用 `S` 简写 `W/development/source-stance`。文中路径均相对于上述仓库；冒号后为行号，JSON path 在必要处补充。材料柱原件与纯材料计算由主代理另行复算，本文不重复其下载或冒称已读那批原件。

## 1. 先给可用于答复的结论

1. **P2 的固定控制 13/13 路线成功、MPPI 0/8 是准确的早期快照事实，但不是完成 64 条四臂实验后的结果。** 该快照只有 `A0C0` 13 条、`A0C1` 8 条，没有 `A1`；C0 与 C1 都在 CPU 上，区别是固定选项与 MPPI 搜索，不能写成 CPU 对 GPU。8 组具有同一物理前序的可配对结果是 8/8 对 0/8。其余 5 条 C0 尚无在此快照内闭合的 C1 对照。
2. **“B9 全零、A8 中7”混入了一个 E 开发查询。** 较早的 `native-registration-confirmation.json` 有 16 条 P2：A8（7 条持续 RR）、B8（0）；外加 1 条 E-development-B（0），合起来才是 B9。更新的 21 条 P2 固定证据为 A11/B10，持续 RR 是 8/11、0/10。
3. 事件时钟修复解决了一个真实的测量定义问题：旧程序把毫秒级低载/再载当作 source 释放/干扰；新时钟要求 **FR 足底高于原平面 1 mm 且 Fz<1 N 连续 40 ms**，到确认时刻才公布释放。**同一批轨迹重放后出现可用 RR 历史，并不等于改过时钟的控制器已通过新的闭环实验。** 21 条旧 `frozen_revisit` 仍全部为 false，修正评分数为 0。
4. `cd_response.physical_cost` 的返程盲区成立：其“进度”是历史最大 x 与 home x 的差，没有返程误差/返程进度项。这个机制与 MPPI 失败相容，但仅靠现有 8 条结果不能证明它是唯一原因。
5. E 的确没有显式材料 belief/不确定性/记忆输入；但有当前足力、足位/足速和公开 source 年龄，不能说“完全没有材料相关信息”。E **已存在** signed route progress、返程势函数、沉陷积分、低负载同足印残差结算和 entropy return；不能把这些都当成下一轮才要加入的功能。
6. F 的 38 参数、每头24个正负差分对属实；**“binary 代价”不完整**。它有 work/slip/sinkage/route/home/duration 连续项，另有 incomplete 与 terminal failure 两个0/1项。当前33/480对只覆盖8/20个头，最远7/24，没有完整头或正式最终评估，不能据此宣布联合训练成功或失败。
7. 14:17 索引实际正式入训 E 为512，F为33对/66查询。早期顶层 `release_registration.released=false` 是03:23旧代，不能覆盖11:58已发布的新代。当前有在途 E/F，不能因为 `jobs` 只列结算记录就说没有在跑。

## 2. 正式 E/F 实际计数：逐已结算 job 重算，而非只抄 header

源：`W/index.json:151–178`、`W/index.json#/jobs`；E 两个闭合项始于 `84998`、`85153`；新代身份 `W/index.json:5323`。复算脚本逐个索引 job 汇总 `counts` 后与 header 一致：

| 指标 | header | 逐 job 求和 | 正确解释 |
|---|---:|---:|---|
| E_formal_used | 512 | 512 | 两个完成批次各256个真实事件 |
| E3_formal_robot_steps | 3,247,980 | 3,247,980 | 两批各1,623,990物理子步；不是512条独立整回合 |
| E3_actual_policy_updates | 2 | 2 | 两次批级更新回执；不是 accepted actor 内迭代数 |
| E3_extra_execution_response_steps | 0 | 0 | 此截止已结算 E_exec 额外响应物理仍为0 |
| F_formal_pair | 33 | 33 | 完整正负候选对 |
| F_formal_query | 66 | 66 | 两条真实查询/对；共享同一配对前序 |

E 已结算的只有 `E3-train-PPO-6301-01`、`E3-train-SPO-6301-01`，均为256 used、version1。总预算是25头×8192=204800，现为0.25%。这里不能把正式 head 数写成“25个头已经各训练了若干”，也不能把闭合物理子步转换成 used 样本。

F 闭合进度重算如下；未列出的12个头没有闭合 pair，不等于没有提交或正在等待的票据：

| 方法 | seed6381 | seed6382 | 已闭合pair合计 |
|---|---:|---:|---:|
| independent | 6（index0–5） | 4（0–3） | 10 |
| A_then_C | 7（0–6） | 4（0–3） | 11 |
| alternating | 5（0–4） | 2（0–1） | 7 |
| simultaneous | 4（0–3） | 1（0） | 5 |
| 合计 | 22 | 11 | 33 |

计划20头×24对=480对、960查询，当前6.875%。`A_then_C` 的 C 阶段在 index12 才开始，所以这些已闭合 A_then_C 记录尚未到 C 阶段（实现 `scripts/w63/ef_joint.py:142–153`）。**pair存在不自动证明参数非零更新**：实际 `updates_A/updates_C/control_exposed` 要读每份 native receipt；此次 repo 的汇总没有这些字段，我没有下载该批数百MB训练包，因而不从排程推断实际非零更新总数。

`W/index.json:352` 的 `latest_native_clocks` 包含 `E3-train-E_Fisher-6301-01` A/B 与多个 F3 plus/minus 在途时钟。`actual_commands` 记录已发过的命令，不全是当前进程；`resource.states.submitted=31` 也不等于31个同时占用的物理worker。两者都不能直接与已结算 job 数混用。

### 新旧发布状态

- 旧 `release_registration`：03:23:31，`released=false`，位于 `W/index.json:5216`。它属于旧入口。
- 新注册：`experiments/terrain_memory/w63/source-stance-v3/registration.json:3–7`，冻结于11:58:36；`common_ready=true`、E/F lane ready均为true（:54–58）；注册 SHA-256 `18c8ab098f6a17080ba42d59db4ef3bc86fda847944f1df2bc49bc7664d808e7`，本次对本地字节重算一致。
- `W/index.json:5323` 的 `source_stance_generation` 新代于11:58:37 opened；运行源码 `dda7a1ee99f732d988dc837c58c171fa5d478d18`，不是当前文档快照 HEAD。
- `docs/S1_DAILY_WORKLOG.md:2173–2177` 的12:03段明确 E/F 与 H 归档并行，PPO6301 A/B 与 independent6381 已真实开始，12:02:25各记录25000子步；那个时刻 used/pair 尚为0，之后才逐批入账。
- 日志 `:2612` 之后另一个“2026-12-03日结”的122880/144对是 **W62** 链，不能当W63当天累计。

## 3. P2 全分母、不同时间快照与可证结论

完整设计由 `scripts/w63/ab_factorial.py:69–102` 直接生成：4个开发材料×2个初始seed×A/B×4臂=64条查询。四臂顺序是 `A0C0,A0C1,A1C0,A1C1`，所以运行早期先出现 A0 两臂是执行顺序导致，不能当 A1 缺失是失败。A0为 frozen_PANN，A1为开发选择材料模型；C0为 fixed_cpu，C1为 mppi_cpu（:91–97）。四臂共享父 support，各为独立真实查询。

### 3.1 21条固定源时钟证据

源：`S/evidence-26fa0cd984d763d2.json:6–31` 及 `#/native_rows`。完整逐例表已保存在 `recount_w63.json#/p2_fixed_evidence/rows`，含父组、臂、source hash、原结果hash、终局和新时钟诊断。

| 臂/场景 | n | 唯一前序 | 原路线成功 | 原重访判据成功 | 新时钟后任意正交集 | 新时钟后≥20%足面积持续40ms |
|---|---:|---:|---:|---:|---:|---:|
| A0C0/A | 7 | 7 | 7 | 0 | 7 | 7 |
| A0C0/B | 6 | 6 | 6 | 0 | 0 | 0 |
| A0C1/A | 4 | 4 | 0 | 0 | 3 | 1 |
| A0C1/B | 4 | 4 | 0 | 0 | 0 | 0 |
| 合计 | 21 | 13（跨臂去重） | 13 | 0 | 10 | 8 |

`positive_eligible_RR` 仅由“干扰前最大RR重叠比例>0”定义，不能当作通过20%/40ms。实现见 `scripts/w63/fr_epoch_evidence.py:61–79`，尤其 :69、:71；最终 `qualifying_RR_after_causal_confirmation` 用的是 sustained（:138–150）。

8条新诊断持续RR的确认后间隔为：1.1016、1.1178、1.1042、1.0920、1.1216、1.1736、1.1674、1.1524秒。均是A，全部仍约1.1秒，不能说已经实现6–16秒 recovered 重访。MPPI唯一持续者是 `p2-ac-m630802-s63092-A/A0C1`，gap1.1216秒，但原路线仍 `task_unmet`。

13个 C0 全部 `task_complete`，8个 C1 全部 `task_unmet`；此21条中未见以物理异常代替路线失败的记录。**“路线完成”还需完整24秒窗口、返回home半径和末端100ms稳定**，定义见 `scripts/w63/ab_physics.py:245–260`。而正式 `T_choice` 允许合法避开重访目标，因此路线成功也不能直接证明材料记忆有效。

8个有匹配 C0/C1 的 support 上是8对配对比较。21不是21个独立材料；只有开发材料、2个预置初始seed，且尚有未闭合分支，不能以这些早期比率宣称泛化置信区间或A×C交互效应。

5/8匹配对出现可测的释放前离散控制权限：三个B组和另外一个B组为0→3，加一个A组0→3；其余三组A是0→0。已核查的是前序一致且真实 applied position/torque 差超过报告分辨率，不是“5组有收益”（`scripts/w63/fr_epoch_evidence.py:105–119`；证据 `#/matched_pairs`）。

### 3.2 “B9/A8”是什么集合

源：`S/native-registration-confirmation.json:3–23`、`#/rows`、`:536–543`。

| 集合 | A | B | 持续RR | 说明 |
|---|---:|---:|---:|---|
| 该文件中的P2 | 8 | 8 | A7、B0 | 总16条，13个source；含13个C0、3个C1 |
| E-development | 0 | 1 | 0 | 额外的E-B查询；E-A因非该native源注册被排除 |
| 混合看全部行 | 8 | 9 | A7、B0 | 正是用户所说分母，但不是纯P2 |

这8条A里7条C0持续成功，唯一C1 `m630802-s63091-A/A0C1` 的最大重叠比例仅0.003400042，即3.400042 mm²（足面积1000 mm²），持续达到20%面积时长为0。其他A的最大比例0.59062–0.99141，持续0.4342–0.4688秒。

### 3.3 37条封口与当前2个完整父组不能混进21条诊断

- `docs/S1_DAILY_WORKLOG.md:2177` 写“已封口的37个P2分支实际占用从未来写盘预留中抵扣86.013 GiB”。这是12:03的**存储承诺量证据**，该段没有37条路线/重访结果。
- 14:17索引有两个P2父组closed：`p2-ac-m630802-s63091-A` 于13:55:17、B于14:13:54，各 `real_queries=4`；行号 `W/index.json:14585`、`:15727`。
- 两父组在该索引内都没有 `verified_assets`。本次无法从已提交文件或索引定位可回读的父组receipt/result，故只确认“8条闭合查询被索引”，不重算其科学终局，也不将它们与早期21条相加（其中已有重复分支）。
- 仍未获得全64条闭合且可重算的四臂终评；“P2已完成”不受当前证据支持。

## 4. 40ms与真正lift-off修正：修的是两层不同问题

### 4.1 source 注册的采样跨度

首批 P1 用500Hz控制拍标记“40ms”，用5kHz原生力复核后16个前序实际连续跨度只有32.2–39.8ms，0/16达到40.0ms。日志多处保存该事实，例如 `docs/S1_DAILY_WORKLOG.md:2129`附近；本次未下载那16个原生轨迹，因此该数为已提交审计记录而非我重新扫描5kHz原件。

当前 `scripts/w63/ab_physics.py:82–87` 把注册接在已完成的原生观测；`ab_target.py:88–111` 要求 Fz≥1N连续加载至少40ms，记录期间 source 的完整方形足印并构建精确并集。注册仍施加 `along∈[-.04,.70]m`、`|cross|≤.065m` 的可达筛选 (:99–106)，它不是“任意动态足印都一定可重访”的证明。

### 4.2 释放事件的物理含义

旧 `ab_target.py:113–125` 在FR力低于1N或离开足印时立刻 release，随后FR自己短暂再载又成为interference。`S/receipt.json` 于09:12冻结的分析显示：

- P1动态32条、forced-gap-v2 24条、早期P2 16条，在第一旧release附近全部仍有大面积FR重叠，全部没有连续几何离地，首个interferer全部是FR本身。
- 例如P1动态旧“释放间隔”1.0–9.4ms，中位3.5ms；最小FR足印重叠仍80.9%–87.8%；足底最大z仍在原表面以下约0.017–0.076mm。不能把这些低载抖动叫作完成离地。
- 全部这些轨迹稍后才有连续几何离地。重放新时钟后，P1动态32条中24条持续RR、forced-gap-v2 24条中10条持续RR；源前序分别16、4个。这里是**同一批物理轨迹的另一项诊断**，增加物理步/正式样本都是0，原终局不改（`S/post-clearance.json#/summary`；`scripts/w63/fr_after_clearance.py:55–75`）。

新 `scripts/w63/fr_causal_epoch.py:34–91` 把低载抖动与真正离地分开：native周期0.2ms；若记录不连续则重置跨度；FR必须 Fz<1N 且足底z≥1mm持续40ms；`release=t` 取确认完成时刻，而非回填40ms之前。确认期间其他脚抢先加载仍记录干扰 (:49–68)；RR随后必须 Fz≥1N、与注册足印≥20%面积交集持续40ms，且没有中间其他足加载 (:69–91)。这里的1N是全足测力，`source_impulse/target_whole_sole_impulse`也是全足量；`cell_resolved_impulse_Ns`仍明确为null（`ab_target.py:109,150–151`）。新事件定义证明加载与离地顺序可观测，不自行证明材料受载剂量足够大或恢复效应已可辨认。

21条证据里的已发选项在“旧低载release与新离地确认之间”的数量为0，能说明这批实际已发动作未因那段时钟重标直接改变。但它只重放现有实际轨迹，`new_controller_closed_loop_measured=false`、`changed_policy_return_observed=false`。`lane-causal-observations.json:3–29` 的 E-B30事件比较也只证明零输出层的初始策略分布相同；该文件明确 `initial_distribution_only=true`、`trained_policy_equivalence=false`。不得推广为训练后策略都等价。

## 5. P2/控制搜索代价与时刻对齐

### 5.1 返程盲区成立，归因强度仍有限

`scripts/w63/cd_response.py:38–41`：

`J_C = work/400 + slip/.5 + Δt/24 - progress/.7 + I(physical_termination or incomplete_window)`。

而 `progress = max_x - home_x`（`ab_physics.py:154,246`），不是返程有符号进度。搜索时域350ms、每350ms刷新、TEMP0.025（`cd_response.py:21–25,131–183`），对各合法模式3个对称样本，再以模式内softmax加权均值重跑验证。在已经到达最大x后，回家近一些/远一些并不改变 `max_x`；同样完成预测窗的两候选可能仅凭省功或少滑移排序，而不直接奖励返回home。完整路线终评却要求home误差≤0.12m，存在目标不一致。

这是具体的实现风险，可用当前代码证明。**MPPI0/8的唯一原因仍不能从这里直接推出**：还可能有有限时域、模型误差、候选/权重、支撑提交延迟、材料项、几何可达和初始场景影响；不能因为解释合理就删除其他原分母或把一个未经对照的修复当成已见效。

### 5.2 C的18/98/348ms标签已补精确原生对齐

日志 `docs/S1_DAILY_WORKLOG.md:264–268` 记载旧汇总“20/100/350ms”实取18/98/348ms；首个fixed-CPU用精确时钟复算后的GRF向量L2差为2.10836、0.98429、27.70252N。实现对4足×3轴的差取范数（`cd_align.py:92–96`），不能把它当单足法向峰值误差或RMSE。

当前 `scripts/w63/cd_align.py:23–55` 的修正按 `start+.020/.100/.350` 的绝对时刻匹配5kHz的post force，容差2µs；对姿态取同一时刻；输入对比取该边界之前实际保持的 `t-.002` 控制命令。老半开500Hz轨迹若没有350ms末端pose，保留null；新分支在 `cd_response.py:44–57` 单独写terminal kinematics，不加物理步。`cd_align.py:101` 把复算新增physics/predictor_steps都记0。

该修正是C读数链的定义修复，不能靠它推断所有旧指标已经一致重算。E的 `ef_learning.py:45–85` 另有control-stream执行样本提取，容许约2.1ms最近邻并保存actual_clocks；它没有自动变成C这套2µs原生force对齐。最终解释20/100/350ms时应查看各自的requested与recorded时刻。

## 6. E：观测缺什么、奖励已有啥、现阶段不能说什么

### 6.1 48维策略观测

`scripts/w63/ef_policy.py:13–43` 的NS=48，构成为足位12、Fz4、足速12、body_xy2、v_ref3、target4、env3、pending_pair4、mask4。没有显式材料参数/状态估计、worldcell历史向量、预测力/恢复曲线、不确定性，也不是循环策略；当前Fz和足位/足速含间接材料响应，target age/release age含公开事件历史。因此可确认“没有显式可迁移材料记忆接口”，不能确认“没有任何材料信息”。

### 6.2 奖励精确尺度

`scripts/w63/ef_cost.py:7–10,17–29`，`ef_policy.py:58–85`：

| 项 | 实现尺度/符号 |
|---|---|
| 时间 | `-Δt/24s` |
| 机械功 | `-Δwork/400J` |
| 滑移 | `-Δslip/0.5m` |
| 沉陷 | `-Δ∫maxsink dt /0.024(m·s)` |
| 路程 | `+Δsigned_route/0.7m = 1.428571.../m`；return阶段负x位移计为正进度 |
| 势塑形 | `γ^Δt Φ_next-Φ_prev`；return为`-home_error/.7`，终点势置0 |
| 终局任务失败 | -1 |
| 低载同足印残差 | `min(0,z_target_at1N-z_source_at1N)/.001m`，观测缺失不虚构信用 |
| 探索 | 已有每时长缩放 `-.01*log π(mode)*Δt/.5` entropy return |

低载残差并非实时状态的 `recovery_m` 常非空：`ab_physics.Options.context` 中它为None，但训练结束后 `ef_learning.py:156–160` 调用 `ef_recovery.observation/settle_observation`，将可识别的同足印1N上穿残差补给涵盖目标时刻的事件。不能只看到context里的None就宣称此项从未实现。它也不是未加载表面真值；实现明确写“low-load matched-crossing sole-height difference, not unloaded surface truth”（`ef_recovery.py:25–50`）。

新E已经随机categorical采样及高斯连续扰动（`ef_policy.py:87–103`），初始四类prior为.32/.24/.12/.32；greedy对相同最大值取第一个，所以初始化greedy Mode0不能直接称作学习坍缩。要判断W63学习后是否坍缩，应使用新版同seed的更新后概率、合法mask、实际issued/commit和reward分项；当前两个已结算首批不足以复用W62全90条曲线Mode0的结论。

低载残差仅在跨足足印与低载crossing实际可识别时有信号。旧lane验证B的 `corrected_observed_low_load_height.measured=false`，理由missing_same_footprint_low_load_crossing（`S/lane-causal-observations.json:23–28`）。这意味着“代码有一项材料奖励”和“此场景给学习者持续有效材料信号”是两回事。

## 7. F：38参数/24对的准确机制与公平解释

源 `scripts/w63/ef_joint.py`。

- 参数是A6、C32（4×8），总38（:17–22）；高斯方向σ=.12、LR=.015、每步向量范数上限.08，参数clip±1.5。
- 每头24对沿8个train材料轮转3轮，A/B按固定公式交替，正负候选共享完整物理前序和query RNG；每个候选仍是真实查询，不能把模拟预测计作这48查询（:136–159）。
- simultaneous每对同时扰动AC；independent/alternating按偶A奇C，A_then_C前12A后12C（:145）。independent在单块训练时把另一块还原初始化，alternating保留已有另一块。
- A_then_C/independent的A只接受`.05*Δcalibration`；alternating/simultaneous的A接受`Δphysical+.05*Δcalibration`；C只在已证实真实issued/committed控制暴露时接受Δphysical，校准差不进C（:163–175；暴露定义:102–125）。
- 这是一种小维黑箱、随机方向两点差分训练，不是通常意义的神经端到端反向传播。“同时改A/C”不等于已经证实协同；有无协同要看heldout factorial、记忆干预与配对成本差。

**F代价不是纯binary。** `ef_joint.py:29–37` 明确为：

`duration/24 + work/400 + slip/.5 + max_sink/.05 + max(0,.70-progress)/.70 + home_error/.70 + I(incomplete) + I(not success)`。

因此它与C代价不同，F已包含home误差。主任务允许合法避开目标，没有强制重访的额外罚分。二元终局会造成不连续跳变，在材料引起的连续差很小时可能掩盖它；但需要用真实cost_terms量级证实，不能把“有binary项”写成“全部学习只有binary信号”。同样，24个方向对38参数可能高方差，却不能单凭参数/样本数字数学上断言必然失败。

F正式最终评估在每头第23对checkpoint后开始（:179–205）。simultaneous主结果shared精确复用为factorial A1C1和两scope shared，新增三个factorial及每scope三种visibility；相同物理查询不会凭别名变成多个独立样本。当前尚无到24对的头，不应把之前开发scope回放当作新版F训练后的因果效果。

## 8. B的-5°/3cm解释：已知事实与尚未验证假说

`experiments/terrain_memory/w62/motion/history-dev-v1.json` 的B初始yaw为`-0.08726646259971647`rad（-5°），A为0，vy均0。W63 `ab_physics.py:74–79` 还按seed加vy ±0.010m/s、yaw ±0.008rad（约±0.458°）。这个角度设置是确定事实。

但当前已提交P2诊断只证明B这批足印零交集，未给出“改变yaw其他不动”的物理对照；也没有在本文已读材料中复算FR/RR实际横向距离恰好3cm。几何上，长约几十厘米的前后足距在数度朝向下会有厘米级横向分量，这与方形足边长`sqrt(.001)=31.6228mm`同量级，是合理解释候选。还需区分初始yaw的世界投影、路线坐标、后足着地点偏移/限幅以及mode3的额外lateral参考。

`ab_physics.py:166–175` 足端bias限幅x22mm/y15mm；mode3路径lateral=.030m，另在commit把y action加.015再clip（:198–200）。这些定义解释为什么“3cm”不能直接当作一个已施加在所有B上的固定offset。现阶段保持为几何可达假说，不将其写为已定位的唯一根因。

## 9. 资源利用与范围限制

`W/index.json:303–349` 的14:17:15快照：W63 width24，共享locked slots20；总cgroup CPU24.1536/25核、available RAM61.267GiB、free GPU95112MiB、GPU utilization0%、scratch505.571GiB。它说明该刻CPU已接近配额而GPU近空，不证明整轮平均GPU0%或GPU管道无效。所有池任务/上传/后处理可能共享cgroup；不能把CPU核占用除以槽数当每个物理任务的速度，更不能把求解器微基准加速直接当整轮提速。

本次未获取E/F最新每条原件、全部P2四臂原件及最新视频；`index`中没有verified_assets的条目只确认索引事实。原有视频与材料柱计算由主代理分工处理。整个审查保留旧结果、旧失败、旧注册及不同窗口分母，不把重放诊断算成新物理，不追加实验，不修改现场任务。

### 本任务关键源阅读范围

- `scripts/w63/ab_target.py`, `fr_causal_epoch.py`, `fr_after_clearance.py`, `fr_release_confirmation.py`, `fr_epoch_evidence.py`。
- `scripts/w63/ef_policy.py`, `ef_cost.py`, `ef_learning.py`, `ef_recovery.py`, `ef_joint.py`, `ef_generation.py`, `ef_plant.py`, `ef3_campaign.py`, `ab_factorial.py`。
- `scripts/w63/cd_align.py`, `cd_response.py`，`ab_physics.py`的注册、context、动作及终评主体；`ef3_registration.py`开发条件与注册主体。
- `S`全部JSON按结构解析并对关键逐例/汇总重算；`W/index.json`全部JSON结构解析，重点jobs、counts、resource、native_clocks、source_generation，而非逐字输出2.95MBJSON。
- `experiments/terrain_memory/w63/source-stance-v3/registration.json`、`w62/motion/history-dev-v1.json`，`AGENTS.md`当前入口及历史规则；每日记录W63段与相关历史段。

没有声称逐字节语义理解所有二进制和数TB Release；本报告能直接追溯的主结论均给出了固定repo身份、路径、行号或JSON path。
