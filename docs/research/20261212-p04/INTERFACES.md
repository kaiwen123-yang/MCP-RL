# 力觉怎样进入原生闭环

2026 年 12 月 12 日，仿真开发接口。原生入口 [closed_native.py](../../../scripts/p04/closed_native.py)，推理 [closed_force.py](../../../scripts/p04/closed_force.py)，预备参考 [closed_transfer.py](../../../scripts/p04/closed_transfer.py)。服务器冻结树以每张 W61 租约的 `runtime` 为准。

**当前预备臂直接改变 WBC 的力跟踪参考。** 原生 MPC 继续按照当拍实测状态和上一拍求解的力重规划，受先前 WBC 动作和物理响应间接影响。单独的否决臂只改变允许起摆的时机。模型未接管实测接触、材料观测、硬限位、接触承诺和底层求解器。

## 一拍内的传递

1. `closed_native.select` 在分支前取真实进场 `w.trace[-66:]`，核时钟和来源。每个 COW 子支在 `configure` 中用 `closed_force.create(w, seed=7651, history=w.closed_history.copy(), method=reader)` 建立独立引擎。学习读出可用 65 拍 student，解析对照用 pd9。实际权重和方法看 `result.json → model.binding`。pd9 只有四足法向力点估计，其余分位与概率缺失。
2. `timed_step → Closed.begin_tick → ClosedForce.step`。决策拍 k 的预测只用至 k−1 拍的关节角、角速率、陀螺，及至 k−2 拍的已执行关节目标。每拍结束后新状态才能进入后续预测。模型输出按 FL、FR、RL、RR 排列，`median` 单位 N。刚到达且时间戳合规时，写入 `ctl.outputs['median'][k−origin]`。不可用、过期或缺历史时按原控制执行。
3. 原生 `ctl.update` 首先读实测力、接触和已发布的材料状态，再进入 `_update_schedule`。基线 `reset_transfer_only` 保留隐藏禁步与已承诺的步。独立否决臂只在已解禁且原生全部允许起摆的拍上，额外要求支撑双足各自连续 21 拍的估计法向力不低于 20% 体重。普通预备臂不施加此额外否决。
4. 触发重规划时，`w62_common.CommonForceControl.replan` 在 WBC 之前组装 14 段力 MPC。当前 `Transfer` 不改这一步。每次 WBC 求解先通过原 `_redistribute` 分配力，随后 `Transfer._redistribute` 仅在仍禁步、`w62_mode is None`、原 W59 允许、支撑双足均有实测接触且已确认承重时，再核对支撑对恰为 `next_pair` 的补集。
5. 令 i、j 为该支撑对，b 为原分配目标，p 为当拍估计。请求差动量为 `0.25 × [(b_i−b_j)−(p_i−p_j)]`。第一足加、第二足减，保持总法向力和两足切向分量不变。差动幅度至多 3% 体重，再取原预载、摩擦棱锥和材料法向上界限制的交集。若零点不在交集内就保留原参考。解禁时立即停止施加，不写入摆腿时钟或改动接触计划。
6. `s1_w54_f_r52_backend.FController.wbc` 用修改后的 `force_target` 形成力目标代价。软地已确认接触另经过原材料逆解 `soft_reference`。力坐标线性项为 `−2 × force_weight × force_target`。当前实测配置 `force_weight=0.01`，差动 1 N 对应每个力坐标线性项变化 0.02。原 W62 收紧法向上界、WBC 全行硬约束、求解器及 PD 映射继续原样执行。
7. `d.ctrl[:]=command` 后核对写入值，每拍仍有 10 个 0.2 ms 物理子步。下一拍实测关节、接触和材料响应再进入控制。下次 MPC 会读取新的质心、惯量、脚位、实测触地时序和 `last_force`，历史力差代价也随其改变。只凭轨迹变化不能声称网络当拍直接改了 MPC。

## 独立核验

- **作用权预检。** D57 旧 P1 的 `short_brake-reset_transfer_only` 各父 250 拍内，支撑对已实测确认且有至少约 ±1 N 差动空间的候选拍分别为 249、249、189、178、249、247、200、159。旧 W59 参考偏量均为 0。此项仅核查控制器存在可用通路，实际消费要看新分支回执。
- **输入证据。** 先核 `history.npz` 时间及 `feedback.npz` 的 `ready`、`median`。每个 `transfer.npz` 的 `rows` 按文件中 `fields` 解码，使用绝对 `tick` 减去 `result.json → window[0]` 作为分支内索引。核 `estimate_i/j` 与对应支撑足读出、`old_i/j`、`raw_delta`、`lower/upper`、`delta`、`new_i/j`。原始测量另存 `measured_i/j`。
- **实际消费。** 每一有效行在 `Transfer._solve` 核 `gradient_i/j`，在 `record_macro_force` 核 `w55-f/control-*.npz → redistributed_force_target` 和 `transfer_support_pair`。分配器的 `w59_requested_wbc_force` 保留修正前值。用 `solved_i/j` 查真实 WBC 解，再按 `applied_mask` 比较 `mapped` 和 `signals.npz → applied_ctrl`。查 `result.json → transfer` 的 `first_nonzero`、`nonzero_verified`、`nonzero_applied` 与 `mapped_verified`。最后两项只证明对应拍完成下发。还需与同父 native 对照，核首个非零修改前共同前缀和首个实际不同的指令、实测力、后续轨迹。若始终相同，不能认定产生了行为效果。
- **任务与约束。** 共同报告全分母走满、原硬约束、输入余量、未绑定起摆、释放后有向进度、功及峰值。状态或求解中断保留为失败。不得按剩余成功样本挑选接线。

## 运行身份

只有执行端通过 W61 原租约派发。下表是模块参数，实际身份必须以已注册计划为准。母端复核不重发。

| 模块参数 | 作用 |
|---|---|
| `p04.closed_native shadow <父号> student` | 同父原生与影子预测，检查全程逐值一致 |
| `p04.closed_native closed <父号> student` | 完成影子校验后，仅在原许可点额外否决 |
| `p04.closed_native transfer <父号> student` | 同父 pd9 解析预备与 student 学习预备，沿用基线门 |

读取 `/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/jobs/<ID>.json` 后，从 `<runtime>/work/p04/<ID>/short_brake-<arm>/` 取分支回执。合并控制臂和新增 MPC 试验必须独立登记并核对其具体方案。

## 与 W62 混合接触 PPO 组合

联合入口 `p04.closed_joint <父号>` 和 `p04.closed_policy.install` 另有一条上层动作路径。实际名单以冻结的 `spec.arm_contracts` 为准。

1. 在 COW 子支的原 B0 执行器上更换 `runner.transfer` 提议函数，保留已有承诺和原执行器。PPO 只在请求新 B0 动作的原生机会点运行，不输出关节命令。未使用力估计的 `ppo_native` 保留原力输入。
2. `median_z` 模式只改策略观测第 63、66、69、72 列的四足法向力，列从 0 起计。切向量、接触状态、记忆、准入门仍依赖实测反馈。检查 `policy.json` 的逐事件 `obs`、`actor_force_z_N`、`mode`、`action` 和 `mask`。对比 `feedback.npz` 同拍估计、`b0-decisions.json` 和 `consumption.json` 中的提交编号及实际起摆，区分已提议、已接受、已消费和仍待执行。
3. `ppo_student` 与 `ppo_pd9` 检验上层输入。相应的 `_prep` 再加入本文件的 WBC 预备差动。单独的 `ppo_joint` 另在解禁后尝试额外否决。无有效否决机会就按计划记为未发。尚未逐项核实的臂不计为已运行。

## 直接 MPC 试验，独立于当前 WBC 和联合四臂

[closed_mpc.py](../../../scripts/p04/closed_mpc.py) 提供 `p04.closed_mpc <父号>`，独立身份 `P04-dev-CLmpcR-<两位父号>`。本模块仅在显式调用时运行。它要求同父的 student 影子校验已闭合。两个分支为 `mpc_pd9` 和 `mpc_student`，都不应用模型否决或 WBC 预备偏量。实测数据见 [00 父直接 MPC 对照](../../../results/terrain_memory/p04/joint/CLmpcR-00.json)。

1. `MPCBias._future_contact_feet` 只保留原生预测接触。原生 MPC 到期且已进入禁步、没有已提交动作、原 W59 双足实测与承重许可满足、估计新鲜时，`MPCBias._solve` 才考虑修改目标。其他拍原样求解。
2. 以上一拍 WBC 的 `last_force` 为基准，在当前预测开始的两段连续 25 ms 内，仅对预测仍有支撑的同一双足施加零和差动偏好。支撑任一脚退出、可用余量消失或估计过期即停止向后延伸。保留所有原接触、时钟、承诺、硬约束及 OSQP 配置。
3. 每段力向量从第 `12×(N+1)+12×k` 列开始，某足的法向力再偏移 `3×leg+2`。原二次代价的力正则系数为 R，两个坐标的线性项分别增加 `−2Rδ` 和 `+2Rδ`。不增加 MPC 次数，不修改 Hessian、约束矩阵、上下界或 WBC 输出。直接作用于计划的证据是实际提交的 q 和发布的力，不能仅以预测值不同替代。
4. `direct_mpc.npz` 包含原始和已应用 q、列号、预测接触、估计、前一拍 WBC 力、差动量、约束摘要、已发布两段力与求解状态。程序核验 P/A/上下界原样、改动列集合、发布值与 `w55-f/w62-horizons-*.npz` 一致，并同原生分支比较首次改变前的共同前缀、首次计划力差和实际指令差。设置了偏好却未改变实际指令时，报告为未传到执行层。
