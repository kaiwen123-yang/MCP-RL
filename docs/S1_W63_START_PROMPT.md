# W63 Codex 启动提示词

日期：2026-12-03（Asia/Shanghai）。这份提示词用于具备实际仓库/D57执行环境的 Codex 续接；发布它不等于本次审查已开始W63实验。下面整段可以直接复制。

```text
继续 MPC+RL 的 S1/W63。先读取当前仓库 AGENTS.md、docs/S1_W62_REVIEW_20261203.md、docs/S1_W63_RESEARCH_PLAN.md、experiments/terrain_memory/s1-w63-research-contract.json、results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/reviews/W62-review/handoff.json，以及唯一每日文件 docs/S1_DAILY_WORKLOG.md。必要证据在 docs/research/20261203-w62-review/，W62 最新执行依据为 w62/index.json 和逐案例原回执。旧对话没有完整逐字导出，不要假装读过缺失部分，也不要用旧入口状态覆盖最新回执。

不要停在计划、骨架或一个 probe。按已经给出的有限科学工作量，完成六条研发线的实际实现、匹配对照、原始结果与负结果，接口具备后同轮自动续接正式实验。先核 D57 实际工作树/未提交修改、PID/tmux、物理时钟、共享租约、原件依赖和资源；保留有效旧任务与独立H任务，不因静态索引settled就杀进程或重开相同实验。不能访问现场时如实报告阻塞，不声称已启动。

W62冻结事实：C0与reduced各自通过A/B原E30→60→300→600；E15头各8192、共122880真实used；F144pairs/288train query、96final和96factorial完成。这些是既有结果，不充W63实际工作量。原600s含回家保持，不说连续迈步600s。科学底座成立，材料历史和联合优势尚未成立。

先纠正研究起点：B0不是全局永远只有1.2s；F训练B是0/144 C暴露，但final B已40/48。当前问题是成熟前无法保护源足印。F9/24对8/24的额外一次只增加0.289mm²交叠，总cost差几乎来自10分罚项；不能称显著协同。NNLS只在旧短窗明显领先，最新16s条件重建神经更好，而真正8ms前瞻普遍输hold-last。C的1e-4是旧1e-5正则的十倍，不能凭系数说虚设。D的delay为2ms命令执行延迟，不是观测延迟；5份真硬不可行和2份可行未收敛分开，10个combined均在软区前body_fall/invalid_contact。

按计划并行六线：
A 同信息材料辨识、前瞻与统一force/inverse/恢复/域接口，保留NNLS、冻结PANN、神经和hold-last/age-only强对照；神经主修正非负谱或能量/耗散势，在线变参能量单独记录。
B 实际源足受载后在t_reg仅用已发生足印注册世界固定目标，前序最多12s；在释放/被覆盖前分支和开放保护、等待、相位、绕行，query24s。目标不跟后足移动，不读未来完整足印，缺源/失败不补抽。P1强制重访与正式T_choice决策任务分开；合法避开旧足印不判决策失败。
C 统一候选mode、执行状态时刻与真实MPC→分配→WBC→mapped/applied链；CPU/GPU对照固定同一矩阵，MPPI外层搜索单列。有限迭代分别给primal可行与dual/KKT精度，备选在当前应用状态重验。GPU批吞吐不是2ms闭环实时。
D 已提交命令队列的应用状态预测、前瞻可行性、偏置独立消融和触地瞬态；保留真实actuator/总PD力矩/关节/接触/材料硬界。任务多数已软，不把新平方slack当新机制；不可行与数值不收敛分别解决，旧whitening负结果保留。
E 同一任务/奖励/options下PPO、SPO、E-Fisher、E-nominal、E-exec，半马尔可夫时长/成本，明确模式熵与可行探索。5seed×5法×8192=204800 planned real used；3节点150条greedy曲线；600条greedy正式决策评价、200条stochastic开发诊断；额外执行响应物理不充used。每个新身份自己的原资格，不借旧E600。
F 四训练方式×5seed×24pairs=480pairs/960真实query；final480，四格480逻辑格可严格复用120后新增360；两个history scope四可见性=960逻辑格、840唯一receipt，复用final shared120后新增720；端到端开发160另计。控制暴露包含成熟前保护/等待，不能沿用W62成熟后布尔值mask掉新权限。校准辅助项与真实物理成本分开；不要求joint必须赢。

精确材料清单、任务几何、加载阈值、reward归一化、动作合法域、缓存/参数干预白名单、随机数和运行身份在development阶段写入 experiments/terrain_memory/w63/registration.json 并冻结，再开放正式heldout。8train/4dev/12heldout核对历史使用，旧见过的材料不称新unseen。shared/private/reset/age-only同目标几何、公开时标、当前观测；源力曲线/冲量仅供审计，不能绕过消融泄露。单模块阴性不阻止预登记交互；只要求每类任务在development有可测通路，不要求每个正式材料先成功。

六研发线共用动态物理池和一位接口整合者。W62有22槽实测混合吞吐、峰占27、目标30，不退回固定六槽，也不盲开30。按现场25核/96GB GPU及RAM、IO、磁盘承诺、实际闭合事件/完整query吞吐扩缩；同头A/B collector原子两槽、单评一槽，native workers全部计量。GPU做有收益的批材料/投影/学习/压缩，快控制不等待大批更新；物理释放后做视频。

所有后台deadline=null、wall_deadline_enabled=false、kill_on_conversation_end=false。不要设置整轮必须几点结束，也不要聊天结束杀进程。保留样本/episode科学预算、自然物理和数值终止、控制周期预算及用户停止。

按原身份完整保存真实物理、updated/used、支持前序、plus/minus、模型/normalizer/RNG、故障QP、5kHz足力与全程视频。视频叠加世界源/目标足印、实际与计划足印、mode/C作用、source/release/reload与PTS。原件运行端直传GitHub Release，核size/digest和源身份，正常非强推整合；GitHub核验后不在我的电脑二次下载、镜像或归档。本轮不新增自动迁移/删除，也不改另行授权H任务。

每天和每个重要事件持续详细写同一个 docs/S1_DAILY_WORKLOG.md：上海日期/事件ID、目标假设、实际改动和冻结身份、当天新增/累计真实工作、解决/未解/负结果、证据与视频PTS、资源并行/等待、论文具体借鉴及边界、GitHub回执、可续接下一步。人工审查条目放自动区外，不重复抄累计数充今天新增。完成每个自然工作块后继续已就绪后继，最终提交可复算正负结论，不以“显著胜出”作为完成条件。

W64保持Go2+Orin NX多速率目标，机载实时与硬件实验另列；当前不得声称已测NX或已做实机，也不要由这份仿真提示词直接操作机器人。
```

## 主要入口

[完整W63计划](S1_W63_RESEARCH_PLAN.md) · [机器合同](../experiments/terrain_memory/s1-w63-research-contract.json) · [W62复核](S1_W62_REVIEW_20261203.md) · [唯一每日记录](S1_DAILY_WORKLOG.md)

正式预算表示本轮计划工作，不表示已开始或已完成。开发阈值和最终注册文件由执行阶段依据实际观测冻结；不能把待实现接口写成当前已有能力。
