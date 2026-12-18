## 2026-12-18 晚 · P12C 结论与 P13 接续

先读 [复算结果与运行目录](results/terrain_memory/p13/README.md) 和 [P13 研究方案](docs/research/20261218-p13/README.md)。P12C 的 66 项已核对 GitHub 签收，四臂均 91/96。P12N 已完成 160 个计算结果，P12M 已于 22:08:41 自动接续。核实进度请以 [冻结树索引](scripts/p13/progress.py)、控制器、W61 租约及实际生成记录为准。早期 GPU 等待目录没有签发，不用通配目录猜版本。当前有效的 C、R、G/H、L、J/D 依次为 e8b8158f23c2、8f308b7b4d19、e769eaac52c7、51e2d804adb9、6c3dbc50edac。禁止重复签发。GPU 训练按前置条件自动串接，J 和 D 至多运行一组。无结束时钟，不为覆盖时长重跑。仅由本机 SSH 操作，CODEX_HOOK=0，保留原发布服务和已核验回收规则。

---

## 2026-12-18 下午 · P12 CPU 扩容

以 [CPU 扩容交接](results/terrain_memory/p12/cpu-scale.md) 和 D57 当前 W61 票据为准。P12N 从 7 路逐步扩到 12 路，P12M 在 N 齐备后最多 10 路模型训练，独立验证先 2 再 14、16。P12F 和 P12C 保持原设置。原冻结提交、登记、资源池、工况和训练预算不变。

交接期间同一个 `p12-n` 会话内，`schedule` 窗口只等待此前签发的租约结束，`cpu` 窗口调度原登记剩余作业。旧 `P12N/latest.json` 可能显示 hold。若 `scale/latest.json` 存在且尚无 `scale/handover.json`，以 `scale/latest.json` 和 `scale/status.json` 核对进度。不要手工移除扩容器自己的 `pool/P12N-HOLD`，它在旧租约全部结束且管理权转移后自动移除。需要人为暂停新发时仍使用对应 work/p04/P12N/HOLD 或 P12M/HOLD。不得重复发票或终止工作进程。核对脚本应使用扩容后版本的 [snapshot.py](scripts/p12/snapshot.py)。

---

## 2026-12-18 · P12 四队列

[IROS 三项创新](docs/research/IROS.md) · [复算与纠错](results/terrain_memory/p12/README.md) · [D57 交接](results/terrain_memory/p12/handoff.md) · [P12 设计](docs/research/20261218-p12/README.md) · [材料重访](results/terrain_memory/p12/material.md)

P09、P10、P11、P11H 已签收。D57 在独立冻结树上运行 P12，优先核验 tmux、各自 work/p04/P12*/latest.json 和实际 W61 进程、原件签收与各分支进度。p12-f 对应 d58151f10c13，p12-n 对应 0627f10af5b9，p12-c 对应 c449e89393ea，p12-m 对应 4ffd1d9e6d93。M 的等待阶段由服务器自己检查 N 的 160 票，不手动放行。仅从本机 SSH，CODEX_HOOK=0，不更新正在运行的源码，不重复签发身份。继续使用原 W61 与 p04-delivery，无后台完成时限。检查学术加速可达性和原发布器的路线回执。保留原件依赖、模型和恢复点，核验后只按白名单回收。

发文主张分别考察接触信息价值与动作承诺的分层 PPO、动作条件多步接触与支撑演化 Transformer、全身可执行性反馈的双向 MPC–WBC。区分 S7 和原生闭环、已到达回传和端到端准时、开发样例和独立确认。此前的 W63 E3/F3 保留状态不变。

---

## 2026-12-17 · P11 两路与三路闭环

先读 [P11 两套并行闭环](docs/research/20261217-p11/README.md)、[现场记录和估算](results/terrain_memory/p11/README.md) 与 [IROS 主线](docs/research/IROS.md)。D57 有两个独立冻结版本，默认 `0c862d20fce6` 对应 `p11-closed`、`P04-dev-PX11-`，唤醒对照 `d0fd8a9b6f57` 对应 `p11h-closed`、`P04-dev-PX11H-`。检查各自的 `work/p04/P11` 或 `work/p04/P11H`、W61 租约、实际物理进度和顶层结果后再判断状态。P09 与 P10 原调度、原发布器和源码冻结树保持不变。已有作业身份不可重发，没有墙钟截止时间，仅 SSH，CODEX_HOOK=0。

恢复时区分 `within20`（修正增量符合预算）和 `changed_full20`（修正确实改变了关节命令且端到端符合预算）。1504 是复测样本，两套实验和两个并行宽度分别报告。独立确认组给出完整任务、冲击、滑移、姿态、功耗和实际位移后再判断控制改善。

---

## 2026-12-17 · P10 与 P09 并行

先读 [IROS 三项创新](docs/research/IROS.md)、[P10 冻结方案](docs/research/20261217-p10/README.md)、[P10 现场交接](results/terrain_memory/p10/README.md) 和 [P09 原队列](docs/research/20261216-p09/RUN.md)。D57 的 `p10-parallel` 使用 `/root/autodl-tmp/MCP-RL-p04-34948efdff17`，与 `p09-iros` 分开。P10 新任务前缀是 `P04-dev-PX10-`，共 659 个。已有身份先核查实际运行、租约、物理进度、`work/p04/P10/latest.json`、`status.json` 和发布回执，不重发。保留 P09 的 CPU 与发布优先权，以及原有 W61 和 `p04-delivery`。仅用本机 SSH，CODEX_HOOK=0。P10 的实验输出由独立存储窗口按签收核对，不清理其他运行树。

P10 优先解决全身反馈时延与持续运动质量。旧权重归因、新策略训练、独立原生控制和离线求解分开验收。只测到装配变快、合批数值一致或离线 QP 吞吐改善，不能宣称真实控制收益。不要用 P09 的原生留出结局改动 P10 方案。

---

## 2026-12-16 · P09 接续与原生闭环

先读 [IROS 三项创新](docs/research/IROS.md)、[P09 执行计划](docs/research/20261216-p09/RUN.md)、[部署与存储记录](results/terrain_memory/p09/README.md)。P09 已在 D57 独立冻结树 `/root/autodl-tmp/MCP-RL-p04-48e17c4feeea` 部署，570 个作业，116,928 个登记位置含复本和重复。以执行计划覆盖下方旧草案的运行状态。

D57 仅从本机 SSH 远控、CODEX_HOOK=0。先查 `p08-v3-after`、`p09-iros` 的两个窗口和 `p04-delivery`，核对原工作树下 `work/p04/P09/latest.json`、实际 W61 租约、PID、更新日志和签收。V3 长训、12 张末评及总结全部签收前不运行 P09 科学任务。已存在的身份只读交接，不重新启动、不手动切换 V3。所有新发任务无后台完成时限。保留 P09 学习输入和所有模型，已交付输出由专用窗口核对后回收，禁止二次打包。

---

## 2026-12-16 · IROS 研究方向与交接

继续 IROS 研究、制定实验或撰写论文前，先读 [IROS 研究主线与三项创新](docs/research/IROS.md)，再读 [P08 结案](results/terrain_memory/p08/iros_review/README.md) 和 [P09 提案](docs/research/20261216-p09/README.md)。后文的阶段性选题按当时记录理解。

三项创新方向为 **考虑接触信息价值与动作承诺的分层强化学习（PPO）**、**动作条件下的多步接触与支撑演化预测（Transformer）**、**基于全身可执行性反馈的双向 MPC–WBC 协同控制**。每批计划写明所验证的决策、强对照、闭环指标和可推翻该假设的结果。先验证不同状态下是否值得选择不同的可执行动作。停走与转向用于检验，`peak`、`track` 用作基线，后腿承重用于诊断，V3 为独立工程线。三项贡献按独立验证结果撰写。研究方向的确认不签发新实验。

---

## 2026-12-16 · P08 结束后的独立 V3 工程试验

[启动条件及队列](docs/research/20261215-p08/V3_AFTER.md)。通过 SSH、CODEX_HOOK=0 查看 p08-v3-after 及其冻结树 work/p04/P08-v3-study/latest.json。原 learn 仍由旧六路调度，665 项、附加技术票及末报告签收后再测。已有同名任务时只读交接，勿重复发票。后续独立 V3 吞吐测试及 512 轮长测不改原科学结果，不自动切换生产路径。

---

## 2026-12-15 晚 · P08 双策略资格与交接

[部署和检查](results/terrain_memory/p08/acceleration/README.md) · 101c92a4f024 树的 work/p04/P08-speed/latest.json 是这次提速流程的现场入口。原训练树 cb4921852235 保留，32 份未发训练需依照资格实测决定实现。确认管理器和 HOLD 所有权，不能重启已签工作。此流程使用用户授权的 tmux 自动接续，不设训练墙钟截止。

---

## 2026-12-15 · P08 正在 D57 执行

[运行地图](docs/research/20261215-p08/RUN.md) · [首批复核](results/terrain_memory/p08/README.md) · [签收和现场](results/terrain_memory/p08/live.json) · [日志](docs/S1_DAILY_WORKLOG.md)

新授权已经启动 P08。原九条队列另加独立 dynamics，使用共享 W61，CODEX_HOOK=0。先查最新现场和摘要，保留各冻结树及 0a2ca64c33fc 的监督目录，勿按旧计划重新签发。p08-final 只汇总九条，dynamics 另查。保持 W63 E3/F3 停发。

---

## P07 结案后的 P08 入口 · 2026-12-15

用户要求先复盘和规划，尚未开始 P08。进入下一轮时先读[P07 结案](results/terrain_memory/p07/final/README.md)、[7913 反例](results/terrain_memory/p07/final/mechanisms.md)、[P08 三项结构](docs/research/20261215-p08/README.md)、[矩阵与判断](docs/research/20261215-p08/DESIGN.md)和[并发与调度](docs/research/20261215-p08/THROUGHPUT.md)。提案规模不等于已获批任务。P07 已到终局，原定时复核已停止，不据旧错误重发。

P07 刚地关节策略、原生分层策略、离线预测和 MPC–WBC 的分母与权限不同。保留强对照和完整失败，包括原生门等价固定等待、风险缺乏组内差异和双向实际时延。保留现有操作方式，通过本机 SSH 远控，D57 的 CODEX_HOOK=0，不调用服务器 Codex CLI。

---

## P08 开发交接 · 2026-12-15

用户已指定把训练和评测加速放入下一轮开发。准备 P08 时先读[同量性能计划](docs/research/20261215-p08/THROUGHPUT.md)和[588 条失败的同指令对照](results/terrain_memory/p07/review/README.md)。按计划为原生 CPU 3、6、9、12 路，GPU 同步与仿真循环、混合调度和公共进场复用安排可核验的开发任务。保留连续 500 Hz 停稳窗口、后期跌倒原始终止、未发位置和原始分母。各项并行档位为待验证方案。先核对 D57 当前作业、原池和可用资源。P08 计划没有自动派发任何训练。仍以操作者电脑 SSH 远控，远端 CODEX_HOOK=0。

---

## P02 现场执行补充 · 2026-12-11

用户已撤销 D57 上的 Codex CLI 授权。开发只从操作者电脑通过 SSH 远控进行。D57 可运行冻结的项目程序、验证和实验，CODEX_HOOK 固定为 0。任何旧启动词中的开发钩子、自动生成草稿和服务器登录要求均已失效。保持原 W61 锁池、旧 E3/F3 暂停、原始分母和已发任务身份。运行树与回执见 [每日工作日志](docs/S1_DAILY_WORKLOG.md)。

---

## 当前入口 · 2026-12-11 · P02

[本轮复核](docs/S1_P02_REVIEW_20261211.md) · [22 部视频和原生信号](docs/research/20261211-p02/VIDEO.md) · [实验方案](docs/S1_P02_PLAN.md) · [D57 启动词](docs/S1_P02_START_PROMPT.md) · [唯一每日工作日志](docs/S1_DAILY_WORKLOG.md)

研究主线为面向自扰动可变形地面的空间材料记忆与模型引导强化学习四足机器人运动控制方法。用户已同意第三版的介质、任务、并行和交付路线。保留原分母与冻结工作树，旧 E3/F3 仍暂停。新任务走独立 P02 工作树与 W61 原池。只在现场核验后按消费者和摘要回收，停止个人电脑和 H 盘归档。后台无墙钟期限。首版含实测离线对照、材料原型和常驻队列，尚无 P02 D57 实跑回执。下方为历史入口，历史派发与归档指令不覆盖本方案。

---


## 当前入口 · P 系列开发 · 2026-12-10

研究主线为面向自扰动可变形地面的空间材料记忆与模型引导强化学习四足机器人运动控制方法。先看 [P01 复核与实测](docs/S1_P01_REVIEW_20261210.md)、[20 部影片与步态](docs/research/20261210-p01/VIDEO.md)、[执行计划](docs/S1_P01_PLAN.md)、[机器登记](experiments/terrain_memory/p01/dev.json)、[Codex 启动词](docs/S1_P01_START_PROMPT.md) 和 [每日工作日志](docs/S1_DAILY_WORKLOG.md)。

W62 原版本保留。W63 在 48186e9d 已结算，用户暂停、旧 E3/F3 hold、全部历史结果及分母保留。仅在独立冻结工作树运行新 P 编号。[P01 调度器](scripts/p01/runner.py) 支持离线检查、并行试件、D57 开发三种模式。D57 最多 4 个父、11 对、22 个新仿真分支，不启动旧票据或正式训练。物理回执、动作、路线和交付单独记账。后台无墙钟完成期限。仅直接交 GitHub，不往个人电脑或 H 盘回档。以下为历史入口，旧派发、归档与清理指令不得覆盖当前计划。

---

## S1 当前执行入口 · 2026-12-10 逐轨复核版

先读[原生轨迹与视频复核](docs/S1_W63_NATIVE_REVIEW_20261210.md)、[下一轮执行计划](docs/S1_W63_NEXT_V2_20261210.md)、[机器登记](experiments/terrain_memory/w63/reorientation/next-evidence-v2.json)、[文献方法](docs/research/20261210-s1-native/METHODS.md)、[Codex 启动词](docs/S1_W63_START_PROMPT.md)和[唯一每日工作日志](docs/S1_DAILY_WORKLOG.md)。

复核基点 397c1ed。W62 原双案长程有效，W63 仍需修复目标足执行、组合扰动和返程。12 条绕行全部在第二次 RR 摆动被重新引导并命中，MPPI 在返程前三秒 32 对全落后。D2 both combined B 触发高度界。保留旧回执与 E3/F3 暂停。六项开发共享同一份有条件的 38+6+30 上限，版本不叠加。无整轮墙钟时限，不随对话结束退出。先查现场实际版本和已有成果。只在隔离树做新开发。

GitHub 直交。停止新增 H 盘和个人电脑归档，不重启旧传输。按新计划第 4 节核 D57、显存和 H 盘，补传可公开的有用缺件，验证逐件可恢复且无依赖后清理无用副本，按北京时间记实账。以下为历史内容，过期的派发、回档与资格指令不再适用。

---

## 当前纠偏入口 · W63 停止新增 E3/F3 派发（2026-12-03）

先读[运行中纠偏与证据](docs/S1_W63_REORIENTATION_20261203.md)和[更新后的启动提示词](docs/S1_W63_START_PROMPT.md)。按用户新指令，保留所有已 submitted/运行任务、继续有效 D/P2；新增 E3/F3 先通过材料信息价值、可靠任务测量、效应量/功效及新版本端到端检查，原大预算不自动放行。原合同、原分母和已发身份不改。

D57 科学树已于上海时间 15:10:26 合并两条 hold，15:10:27 出现首条 superseded 回执；已核 E3/F3 未发票据 1,870/1,079，缓存尾部新增 0。[现场证据](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/reorientation/hold-effective.json)。该规则把未发票据 superseded，已 submitted 的租约等待者也保留。当前审查快照14:17为E512 used、F33pairs/66query，不是零训练。

允许必要的真实5kHz轨迹/人工视频定位事件回归，不新增全仓mock/import/smoke套件。D57 的独立 journal 已在发布事务间隙切换到按上海日期原位更新的摘要；历史事件、人工段和运行中的科学调度器均保留。后台无整轮墙钟截止，GitHub直交后不新增用户电脑归档，独立已授权H工作保持。

以下内容是纠偏前的计划/执行历史；“六线”“正式预算放行”等表述不能覆盖本入口。

---

## W63 已在 D57 按冻结源码运行（2026-12-03）

先看[实时执行索引](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/index.json)和[每日工作日志](docs/S1_DAILY_WORKLOG.md)。共享物理、原件直传与每日发布分别由 D57 tmux 的 `w63-science`、`w63-release`、`w63-journal` 续接。W62 结果冻结，正式 E/F 按 W63 开发观测注册放行。下文“计划已发布”记述本轮启动前的历史。

W63 正式 E/F 训练与 H 盘归档并行。科学注册与逐任务资源租约决定训练准入，H 盘双端回执决定对应文件的 D57 退役。

# 当前入口 · W62已结算，W63六线计划已发布（2026-12-03）

先读[W62完整复核](docs/S1_W62_REVIEW_20261203.md)、[W63研究计划](docs/S1_W63_RESEARCH_PLAN.md)、[启动提示词](docs/S1_W63_START_PROMPT.md)、[机器合同](experiments/terrain_memory/s1-w63-research-contract.json)、[本轮交接](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/reviews/W62-review/handoff.json)和[唯一每日记录](docs/S1_DAILY_WORKLOG.md)。本入口覆盖下方历史“当前/运行中”，旧实验仍遵守各自冻结合同。

冻结审查`0d796efd`：W62科学队列settled；C0和reduced各自A/B原E30→60→300→600通过；E15头各8192、共122880真实used，修正原资格136/136通过。90条learned曲线全Mode0、0guided；reachable0/102。F144pairs/288train、96final、96factorial完成；四臂8/24、8/24、8/24、9/24，额外成功为0.289mm²几何边缘，总cost收益主要由10分门槛消失造成，联合物理优势未成立。已有进步保留，不能把稳定路线与材料机制混同。

关键纠正：B0已有恢复重访例子；F训练B的C暴露0/144、final40/48。NNLS旧短窗领先不代表最新16s全面胜出，真正前瞻仍输hold-last。1e-4不能单独判执行无权。D五硬不可行、两可行未收敛分开；10combined全在材料区前跌倒/非法接触，当前是2ms命令执行延迟，不是观测延迟。GPU43–48倍是离线批量，NX实时未测。详情和原件见[证据](docs/research/20261203-w62-review/README.md)。

W63：A同信息材料预测/统一执行接口，B因果注册固定世界足印与成熟前时序选项，C执行一致规划，D命令队列/前瞻可行性/触地瞬态，E半马尔可夫任务奖励与可行探索，F严格记忆和联合消融。六线研发并行，只有共享接口由一位整合者维护；通路可测后续接，不要求每模块先正收益。正式任务允许合法绕行，强制重访另列。目标只使用t_reg前观测，源获取≤12s、query24s，未得源不补抽。

E计划5法×5seed×8192=204800真实used；F4法×5seed×24pairs=480pairs/960query，final480、四格额外360、两scope记忆额外720、端到端开发160。所有数为计划，本次W63实际训练/物理/新QP/实机=0，未观察D57现场。启动先查工作树修改、PID/tmux、物理时钟、租约及依赖，保留有效旧作业和独立H任务，不机械重跑已有资格/统计，不热换运行身份。

共享动态物理池延续W62实测能力：22槽混合吞吐有证据、峰占27、目标30不是最优证明。依现场25核/96GB与CPU/RAM/VRAM/IO/磁盘承诺扩缩，同头A/B原子两槽、单评一槽、native workers全计量；不退回固定6槽、不为满显存造工作。物理释放后视频与交付并行。

所有新后台deadline=null、wall_deadline_enabled=false、kill_on_conversation_end=false，不设置整轮完成时刻；自然科学预算、物理/数值终止与控制周期预算保留。真实actuator/总力矩/连续关节/材料硬界不改软。GitHub非强推、原件D57直传并核size/digest，核验后不在用户电脑二次归档/镜像；不新增迁移/删除、不改已授权H。每日只写docs/S1_DAILY_WORKLOG.md，上海日期/事件ID、当天增量/累计、具体改动、解决/未解、负结果、视频PTS、资源与回执详细记录，人工条目保留在自动区外。

---

## 以下是W62执行期间形成的历史入口

# 历史入口 · W62 在 D57 执行中

继续本项目时，先看 [W62 实际运行索引](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/index.json) 和 [上海每日工作记录](docs/S1_DAILY_WORKLOG.md)，再核 D57 的工作树、tmux、PID、物理时钟及共享池租约。保留在跑的 W61、W62 和独立归档任务。W62 各头、资格与评价使用各自的冻结身份，复用现有调度器续接已经就绪的后继。

11 月 30 日审查提交 `e2da000d` 保存了 W62 的启动前预算。此后的共同控制器 C0 与消元对照均各自通过 A/B 原 E30、E60。E 五法的三个学习种子均完成首个正式配对更新，每头实际使用 256 条，合计 3,840 条。F 的 B 案短间隔开发结果保留在 v3，后继 v4 在同一世界格登记 A 案短间隔与 B 案恢复间隔。各版本真实物理、训练、未运行项及资格以索引的最新回执为准。

共用动态物理池，双 collector 原子申请两槽，单物理评估占一槽。新后台保留原科学工作量和自然终止，墙钟截止为空。GitHub 原件由 D57 直传并核验；另行授权的 H 补档按逐项读回、源身份和后继依赖回执执行。进度统一写入既有每日文件。

2026-12-01 起，D57 的 RTX PRO 6000 专供 MPC+RL。共享池在实际待运行作业上依次检验 18、20、22、24、26 槽，并按 CPU、RAM、显存、I/O、已承诺写盘量和实测物理吞吐增减准入宽度。已测档位、实际占用峰值、GPU 用途和回执见[专用算力实测](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/operations/dedicated-capacity.json)。当前票据与正式训练头继续使用各自冻结的科学身份。

2026-12-01 18:24（上海）起，按用户指令将 E 的优先采样目标从 8 路提高到 10 路。五个已就绪的独立策略头各原子取得一对 A/B 槽，每个头按自己的 128＋128 个闭合事件更新。资源允许时先补足采样路数，达到目标后恢复全池次序。每路用真实 PID、同版本物理时钟和闭合事件的增长验收。[当前调度配置](experiments/terrain_memory/w62/operations/dedicated-gpu.json)。

2026-12-01 20:33（上海）起，后续新登记的 E 正式 A/B 采样按各头的版本切换点加载已发布的 M1 精确 FP64 包内缓存。E-exec 的实物响应继承产生其数据的那一批的执行实现。每个实际采集器在第一次命中时写入 PID、库摘要和缓存计数，正式事件以原更新回执计入。[切换登记](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/operations/formal-m1-cache/registration.json)。

## 2026-11-30 审查与计划发布时的入口


先读 [W61完整复核](docs/S1_W61_REVIEW_20261130.md)、[W62研究计划](docs/S1_W62_RESEARCH_PLAN.md)、[启动提示词](docs/S1_W62_START_PROMPT.md)、[机器合同](experiments/terrain_memory/s1-w62-research-contract.json)、[当前交接](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/reviews/W61-review/handoff.json)和[每日记录](docs/S1_DAILY_WORKLOG.md)。本入口覆盖下方各历史“当前/待执行”；历史运行仍遵守各自冻结合同。

审查快照1fd85c6c：W61正式E used59392/73728，七个正式头达8192；额外Fisher单计。112终评=40原E30/E60通过+59完整机制不达标+13技术中断；59完整窗708目标仅100达成，均走完身体路线回家。F真joint已48pairs/96query/12次双头改变，但query仅.76s、四臂unseen均3/6，联合优势未成立。50k补评、RNG修复、weighted-mean MPPI、等式消元局部E60都已做，不重复旧TODO。源码和原件确认无约束载荷分配→QP前材料反解→缺共同材料力域；四次异常target1.3kN至25.7MN，实测64–77N。七份新E失败QP原硬约束LP可行，不等于已同预算OSQP修好或真实闭环安全。

W62改变共同控制器/可达接触任务/动作权限，必须新身份；本次仅审查、只读复算和计划发布，新训练/物理=0，未核服务器实时状态。启动先查实际PID/tmux/物理时钟/租约/已有修改，保留有效W61原任务，不重复开W61或热换运行语义。旧W59、W61资格/失败/分母不改，不跨版本借E600。

公共X由D主责：复用等式消元、约束载荷分配与因果材料可达力域、确定近零反解边界；C0先用冻结名义先验/observer，不等待A新模型。A材料c/z和短模型，B公共B0及独立B1足印轨道，C真实执行映射MPC，D任务几何/内模，E五臂执行几何，F完整历史query联合。六线开发并行，C/E/F不等B1获胜；满足最小共享接口后继续正式实验。单模块阴性不禁止预登记A+C/B+D交互。每线主方法和强对照，不能只交修bug或空框架。

E五法PPO/SPO/E-Fisher/E-nominal/E-exec×6201/6202/6203×8192=122880 planned used；曲线2048/4096/8192、不筛seed。旧机制120 planned长窗，资格/曲线另计。F四方式×三seed×12pairs=144pairs/288query，16s完整历史任务；96unseen+simultaneous三头96个2×2。主比较等真实query，块更新次数披露；query缺机会仍计task_unmet，不删除或重采。详细定义以W62合同为准。

六研发线共享一个动态物理池，双collector原子两槽，单评价一槽，native workers全计量。W61峰值16、14槽有有效观测，末6槽空队列不是最优证明。按25核/96GB及其他项目实际CPU/RAM/VRAM/IO余量与吞吐准入；GPU用于有收益的批量模型/候选，视频物理释放后制作，不为显存占满造工作。

所有新后台deadline=null、wall_deadline_enabled=false、kill_on_conversation_end=false；保留科学预算、自然物理/数值终止及控制周期预算。GitHub正常非强推，必要原件运行端直传Release并核size/digest；交付后不在用户电脑二次下载/镜像/归档。本计划不新发迁移/删除、不改变此前另行授权H任务、不动他项目。唯一docs/S1_DAILY_WORKLOG.md按上海日期/事件ID写详细可读总结，新增/累计分开，保留负结果/未运行/视频PTS/资源/回执和续接。

---

## 以下为2026-11-28至29形成的W61入口及更早历史

# 当前入口 · W61 六线实验已在 D57 原工作树执行

按 [W61 运行索引](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/index.json)、[上海日期的工作记录](docs/S1_DAILY_WORKLOG.md)与 [W61 合同](experiments/terrain_memory/s1-w61-research-contract.json)续接相应的固定运行。研究数据和实际运行的资格按[具体基线身份](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/reviews/W59-review/handoff.json)追溯。六条研发线共用 D57 的同一个物理池。2026-11-29 用户授权在六槽实测基础上试八槽及以上。当前试运行宽度、已证实宽度及共享余量见[并发实测](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/capacity-20261129/width-selection.json)，双采集任务原子持两槽。按用户 2026-11-28 的新指令，已关闭、后继不再读取的项目过程文件可并行归档至 H 盘，目标端逐项读回并复核源身份后释放相应 D57 副本。正在采样、恢复、训练、验证或被其他工作树引用的输入继续在线。

当前 E 训练采用每头独立接续，入口为 `scripts/w61/dispatch_independent_heads.py` 与既有 `w61-e-independent-heads` 会话。每个双 collector 批次原子持两槽，冻结终评、学习曲线和训练共同读取实际准入宽度。`w61-e-media-render` 在物理释放后制作完整视频。头的版本、接续回执、真实 GPU 汇批结果与生产后端见[当前资源策略](docs/S1_W61_RESEARCH_PLAN.md#10-算力与并行六研发线共享动态物理槽)及[每日记录](docs/S1_DAILY_WORKLOG.md)。启动前核对已经运行的进程和租约。

## 2026-11-28 发布前的计划入口

发布前main的d6802d35存储回执已记六个W61工作树；优先核实其分支/修改/运行与引用并续接，不创建第二套W60或重复W61。该回执和同期每日条目保留。W59科学结果仍以c8378bea冻结；工作树被引用不等于已训练，现场状态待核。

先读[W59最终审查](docs/S1_W59_REVIEW_20261128.md)、[W61当前计划](docs/S1_W61_RESEARCH_PLAN.md)、[W61启动提示词](docs/S1_W61_START_PROMPT.md)、[机器合同](experiments/terrain_memory/s1-w61-research-contract.json)、[基线交接](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/reviews/W59-review/handoff.json)、[方法与视频证据](docs/research/20261128-w59-review/README.md)。[2026-11-26研究地图](docs/S1_ALGORITHM_REDESIGN_RESEARCH_20261126.md)保留更广路线；当前执行统一由W61入口管理，不把旧文档中“W59待执行/运行中”当最新事实。

固定审查c8378bea：W59于2026-11-28 07:25:58+08自然终局，400 attempts、active=[]；129 passed、264 horizon、5 execution_error、2 ENOSPC。真实PPO used14336，imagined0，四臂未匹配。名义B3/Fixed-action各A/B E60；5901@4096为A E60、B E600；5902@8192为A/B E60。5901B在471.444s完成十往返，随后128.556s保持，总窗600s；不跨身份借资格、不说PPO连续行走600s。24机制窗都完成路线回家，但0个12/12；288目标中168无指定source，不能当24次摔倒。六个WM训到50k，现有长滚动/准入证据来自10k，不能外推最终50k已评。

W59方法、actor、plant、原合同和结果冻结，不为全gate变绿继续迭代。50k补测、RNG修正、36.774s WBC失败诊断与新算法均用W61新身份；它们与主算法开发并行。当前本轮仅审查/设计发布，未启动W61训练、物理或实机。启动前核实际job/PID/tmux/物理时钟及资源，保留有效任务，不以仓库快照冒充现场。原件/配置/normalizer/build/RNG按原receipt解析，缺字段先取证，不编造。

A条件PANN/一致离散WM，B受控轨道族/真实接触/过渡，C拓扑保留GPU采样与有限步精化，D可实现任务惯量/混合内模，E混合事件策略/执行几何更新，F实际联合训练。每模块先一个主实现，不要求十五条候选同时完成。六线隔离worktree与固定依赖，公共接口/配置/日记单一整合者。仓库已有s1_w60_columns等历史r60文件，禁止覆盖当新模块。

E首批正式PPO/SPO/E-score×6001/6002/6003×8192=73728 planned distinct real used，统一真实模式+连续轨迹+持续时间接口；旧3D仅定向开发检查。实际torch验证高32位seed风险，使用少量独立持久RNG并保存状态。2048/4096是曲线节点，不以八状态首步均值符号筛seed。F首版固定骨干/控制器，联合A适配映射和C状态条件提议头，执行support→有限适配→当前候选真实query→明确黑箱或可信梯度外层；不能只交接口或将依赖参数的planner漏出梯度。

先单模块可信测量，再A+C/B+D的2×2与E固定组合，最后同组件分别/共同训练。单模块未正收益不妨碍有依据的预注册交互研究；不改奖励/seed追正、不把W59已用heldout当W61独立最终集。SuperMimic只用官方论文与源码，排除个人学习复现；NeuralActuator不限制整体设计。

这一初始版本于 2026-11-28 采用六槽，W59 当时六路总吞吐较四路高 57%–65%。2026-11-29 起使用本文顶部的动态物理池与现场吞吐选择。依据当前CPU/RAM/显存/IO/他项目余量准入，双collector原子持两槽，六槽最多三campaign，native workers全计量。GPU材料/模型/规划与物理按瓶颈并行。hybrid observer1.626倍是回放，完整闭环尚待W61实测；训练吞吐不冒充机载实时。

所有新后台deadline=null、wall_deadline_enabled=false、kill_on_conversation_end=false，不传墙钟完成时刻；自然数据/回合工作量、有限控制周期预算、数值/物理终止及用户停止保留。GitHub非强推整合，原件运行端增量直传并核size/digest；交付后不在用户电脑二次下载、复制、镜像或归档。本计划不自动迁移/删除原始数据、不影响其他项目。

唯一[docs/S1_DAILY_WORKLOG.md](docs/S1_DAILY_WORKLOG.md)按上海日期、事件ID详细记录目标/假设、具体改变/身份、真实采样/更新/进度、解决/未解、正负证据、资源并行、论文范围、发布和下一步；不另建竞争日记。具条件后继同轮持续推进，计划/文献/局部probe不算完整算法。

---

## 以下入口与原合同属于历史，仅约束相应旧身份

# 当前入口：W57/W58已结束，W59官方方法融合研究待执行（2026-11-26）

先读[最新完整审查](docs/S1_W58_REVIEW_20261126.md)、[W59研究计划](docs/S1_W59_RESEARCH_PLAN.md)、[官方SuperMimic与近邻](docs/S1_W59_OFFICIAL_METHODS_20261126.md)、[新启动提示词](docs/S1_W59_START_PROMPT.md)、[机器合同](experiments/terrain_memory/s1-w59-research-contract.json)与[交接](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/reviews/W58-review/handoff.json)。以下旧“当前”、W57/W58未完成、并发数及旧学习预算属于历史，不覆盖本入口。

固定审查 `ef500f31`：W57 full/blind各8192去重转移/32updates，PR A/B各自原E600通过；PR仍是P0训练R与P1冻结组合。W58 finished，56attempts=53自然终局+3技术中断，最终G0/M1，joint训练0。G1改善off-time却恶化slip；M2恢复链存在误差抵消；P2八条正式full机制中3413次非空历史干预0赢家改变。稳定基线成立，材料历史因果收益未成立。`current.json`中W58旧isolated_development片段滞后，查日期较新的w58/index/outcome；启动前仍须核现场确切job/PID/时钟，不以静态文档冒充现场。

W59只依据官方SuperMimic论文v3与官方源码，不使用用户个人复现记录/权重/数据。连续并行推进M3物理记忆+执行WM、P3动作条件规划、R3短想象与真实critic、固定足印机制/原路线评价。四学习臂PPO-full/Diff-full/Diff-private/Diff-fixedWM，三个学习seed5901/5902/5903，条件预算及独立保留集按机器合同，不把计划数量算已运行。

物理默认3槽，依当前实测和其他项目余量扩4–6；双collector原子持2槽，6槽最多3campaign。GPU用于批量模型拟合/候选预测/想象，不为显存占满做无效工作。后台deadline=null、wall_deadline_enabled=false、kill_on_conversation_end=false；原模拟时长、物理终止和用户停止有效。GitHub非强推整合、D57原件直传并核验后不在用户电脑二次归档；不自动迁移/删除数据、不动其他项目。唯一[每日工作日志](docs/S1_DAILY_WORKLOG.md)按上海日期详细追加，事件ID去重。

本次仅审查、离线证据复算与计划发布，W59代码/物理/模型/策略更新=0。具条件的后继按完整合同同轮推进，不仅交框架或一次探针；无效模型/动作的阴性证据保留，不重复旧负版本、不放宽plant硬界。旧已运行身份仍遵守其原合同，新W59以本入口及计划为准。

---

## 历史入口：2026-11-23形成的W57/W58续接说明

# 当前执行入口：W57正在收尾，W58三线后继已规划（2026-11-23）

2026-11-24 并发修订。W57 的 full/blind 均完成 8192 条及自然尾回合，用户随后要求在条件允许时将独立冻结评价扩到六个物理槽。当前 W57 评价按同一共享租约做 2→4→条件 6 的实测扩容，保留原 dispatcher 的资格判定及逐 case 身份。此前要求等待 W57 自然结束的条款继续适用于 W58 物理迁移。[评价调度合同](experiments/terrain_memory/s1-w57-frozen-evaluation-slots.json) · [实际物理进度](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w57/dispatch/evaluation-parallelism.json)。

先读[本轮完整审查](docs/S1_W57_REVIEW_20261123.md)、[W57收尾与W58完整计划](docs/S1_W58_RESEARCH_PLAN.md)、[新启动提示词](docs/S1_W58_START_PROMPT.md)、[机器交接](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/reviews/W57-review/handoff.json)，再核最新[current.json](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/current.json)、[w57/index.json](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w57/index.json)及现场确切job/PID/tmux/物理时钟。审查快照fd4ede8d（2026-11-23 19:20:56 +08）仍为executing；full8192/32updates完成，blind7424/29updates＋6partial，后续冻结评估等待。不要用下文历史“未执行”覆盖真实进展，不把快照当现场当前值。

稳定名义F为接触力QP MPC＋WBC；旧r55/r60 A/B各自原E600十往返成立。W57新资格目前是M1+B A/B原E30、M1+P A原E30；训练E60不代替最终冻结资格。M1短预测改善但释放→跨足重载退化；P1已在线消费材料，但333次非空私有历史干预0候选排序翻转；R真实学习且有交接权限，收益尚待冻结对照。小幅离力首因已定位到末摆动早触反弹，新P原E30也存在，不按已确认承载后失载来修。

## W58 D57 实际续接（2026-11-23，Asia/Shanghai）

W57 冻结采样和后继沿原两槽运行。W58 已在独立树完成 G1、M2、P2 和 v2 几何实装，保存状态复算与原件回执见 [W58 运行索引](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w58/index.json)。M2 整回合保留、W57 的实际时钟与 dispatcher 优先查现场。D57 整合目录为 `/root/autodl-tmp/MCP-RL-w58`，`work/w58/runtime.json` 指向执行源码快照。tmux `w58-unified-dispatch` 独占 W58 物理调度；`w58-github-integration` 与 `w58-d57-delivery` 负责跨日事件和直接交付。下方计划形成时的数量保留审查日期。

## 本轮执行顺序与边界

1. **保持W57正在运行的身份与双物理槽。** 让匹配blind、自然collector末段、B/P/R/PR原资格与16机制、匹配blind4机制、条件长资格和独立private-short-A后继按原合同自然完成。83D W57-R1-event83-v1、同版本128×2、旧W44冻结不变；不重启有效job、热换M/P或热加collector。PR是P0训练冻结R＋P1，不叫联合on-policy训练。
2. **并行开发G/M2/P2。** G处理真实早触、参考连续接管与承载建立；M2处理源释放→跨足重载预测及可辨识低维状态；P2分离接触可用时长与历史作用，以同候选/同权限比较full/private。保留原plant/材料/摩擦/总力矩/非足接触等硬界，不调软材料或造oracle。已做2s事件层仍无历史赢家差，不能只延长horizon。
3. **新v2机制先声明真实几何。** 旧6/12、7/12保留；身体穿越不算同格重访，不事后删无交叠事件。冻结共同G/M/P/路线后做16条开发矩阵，开发用于选方法就不可再当held-out。历史有可用动作/任务信号后，按完整计划同轮推进新联合runner及5801/5802/5803三学习seed的full/private-blind；每head累计最高8192，条件总上限49152 distinct。当前P0/5701 runner不能直接复制充当三seed；独立验证三seed最少32机制episode，另取各身份原资格。
4. **W57全部dispatcher及后继自然释放后迁移统一池。** W58默认3物理槽，实测总吞吐/每流/其他项目余量支持时扩4–6；双collector原子取得2槽，禁止各campaign占1槽互等。4个显式native材料worker计入配额，数学线程=1不足以限制它们。25核/96GB按实际可用资源使用，不占用其他项目，不为满显存造计算。24路数据迁移不是24物理槽，本计划不启动迁移或删除。
5. **连续完成已授权且具条件的后继。** 一次探针/一个小修补不是轮次终点；不原样重跑已定负版本，不做无依据参数网格；新身份逐case自己取得原E30→E60→条件E300/E600，不借旧资格。现场事实变化时先核来源，仍运行就如实记running。
6. 所有新后台deadline=null、wall_deadline_enabled=false、kill_on_conversation_end=false，不传deadline-unix、不设固定墙钟完成时刻。原模拟时长、路线资格时限及物理/数值终止保留；不因对话结束kill后台。
7. 小代码/协议/结果及时合并最新main推GitHub，完整必要原件/视频/checkpoint由D57增量直传Release并核size/digest，不强推、不覆盖动态索引。GitHub核验成功后，不在用户电脑额外下载、复制、镜像、打包或归档；保留被引用/续训所需原件，不自动删除，不借用户电脑VPN/SSH转发。
8. 每天在唯一[docs/S1_DAILY_WORKLOG.md](docs/S1_DAILY_WORKLOG.md)按Asia/Shanghai、事件ID详细追加目标/假设、身份/修改、实际物理/训练新增、解决/未解、正负证据、资源/并发、GitHub回执及续接。跨日不重复计数，多代理由唯一整合者合并。

[W57原计划](docs/S1_W57_RESEARCH_PLAN.md)及其旧提示词继续约束已运行W57身份；后继以[W58计划](docs/S1_W58_RESEARCH_PLAN.md)为准。以下所有旧“当前/下一步”、PPO禁令、并发数和截止/归档约定仅属历史，不覆盖本入口。计划发布不是新实验成功。

## 历史：W56执行入口（已结束）

在 D57 按[逐身份资格与进程](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w56/phase.json)和[执行计划](docs/S1_W56_STABILITY_PLAN.md)续接 Go2/TM02。r55 A、B 均已完成原 E600；r57 消融均已完成 E60。r58 A、B 均通过 E60，两条 E300 在各自最后一次成功 MPC 记录后失去推进，原位恢复未能续接，按用户授权终止并保留原件。N/r59 原 E30 未贯穿材料。

r60 在独立工作树用相同的冻结材料权重、本构、因果窗口和 WBC 法向参考，把在线材料求解移至 CPU FP64 原生批处理。A/seed1 与 B/seed2 各自从原 E30、virgin、t=0 重新取得完整 E600 资格，均完成十次合法材料往返。W56 本轮任务和交付已结束。从[r58 中断与恢复实录](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w56/c/r58-e300-recovery-outcome.json)和[r60 同输入核验](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w56/c/r60-interface-qualification.json)区分旧任务中断、新后端数值验证与机器人实际成绩。

最多两条重物理加一条材料计算线，保持冻结 actor、原物理时长和硬界。后台 deadline=null、wall_deadline_enabled=false、kill_on_conversation_end=false。完整原件在 D57 直传 Release，保留 checkpoint 和被引用原件。

## 以下 W54 入口及执行约定属于历史

# Codex当前入口：W54已执行并交付，尚无原E30资格

更新：2026-11-17（Asia/Shanghai）。W54从df07c4b实际实施F/N/C，完成9次不同版本原E30、0次通过。全部物理任务按原条件自然结束，当前无活动物理任务；没有合格内核，seed2及E60/E300/E600未运行。新PPO samples/updates/donor=0。

先读轻量current.json及w54/index.json（均在results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/），再读w54/f-r52-actual-analysis.json、n-r48-analysis.json和task-c-r52-friction.json。续接工作区为/root/autodl-tmp/MCP-RL-w54；旧本地与服务器修改、W44完整checkpoint/resume和原件保留。

F/r52包含本轮成组修复及有证据的接触点、2ms held-input、载荷建立和真实摩擦可行集修订，但5.600s body_fall；4.920s已降高，先于5.325s材料加载。N/r48在8.3568s躯干触地；E/nominal接线已核对，候选仍可满足足域代理却预测低机身。记录尚未把剩余问题唯一归结为另一项明确接线错误，不能盲改权重、阈值或原样重跑负版本。12次跨腿地块重访不等于材料记忆收益评价。

C完成修后r52自然16个输入状态/224个力区间的完整GPU力序列优化和CPU独立复算；物理μ=.5，CPU/GPU共同内接轴斜率μ/√2，16/16通过。没有GPU WBC/材料/在线收益资格，历史外包方锥结果已明确纠正并保留。

共383713物理子步，9任务进程合计4263.539333 CPU-s（1.184316核时），有效双物理重叠41.1324s。29个Release资产含9全视频，size/digest已核实。全路径、命令、版本、失败与发布回执在独立w54索引；原大index只作历史。

后续仍先核具体job/tmux/PID和修改；如有已运行同身份则续接。所有后台deadline=null、wall_deadline_enabled=false，无到点kill或对话结束kill。后续有明确的模型/执行改动再建立新身份；不复用失败资格，不直接启动E60。GitHub交付后不在用户电脑下载、复制或归档科研文件，不删除被引用服务器原件。

## 以下为W54形成时的执行约定与历史

## 已确认事实与本轮工作

N/r42 恢复真实交替支撑与连续前进，最大 x=.723845m；6.0274s 首次材料受载，6.4656s 材料域退出，末 z=.290389m、无非足力。末次 FL 以-.9558m/s 落到新地块，1.6ms 内进入下一越域候选；最后实加1194.56N，1206.81N候选未施加。不是body_fall，也没有材料往返/跨足记忆收益资格。

F/r43 在材料前反复失去支撑与降高，3.120s控制器不可行：六行0>=1.70025764Nm。五项已证问题是当前静态力矩/映射界复制到未来、绝对时钟忽略迟落足、悬空stance anchor、删力改变身体加速度目标、未来落点回退旧锚；另有已知dry friction模型缺项。末速/末加速度本来为零，PD瞬时映射正确，首摆动无饱和，不能重复认领这些为新修。

W53 两有效物理任务重叠0s；零步初始化两次另算，E30通过0、后级未运行、PPO/donor=0。N导数热段约9.80核、整任务5.98核，F约1.02核。C仅局部GPU模型/矩阵，无完整求解/在线收益。

1. F一次完成上述接触事件、承载交接、实际触地锚、未来落点传播、独立身体目标与执行可行性修复。原WBC总力矩/mapped-u/关节硬界保留，SRB不冒称完整未来关节保证。摩擦处理进入模型和约束。名义2Hz允许被真实承载延后，实际相位如实记录。
2. N保留r42完整运动，以确定性触地前执行算子主动提前减速，统一真实500Hz/native forward/FD与原2ms位置hold。新增动态记忆必须进入状态/转移/导数，或真实/预测同样冻结。旧R10已试近地软惩罚/局部弹簧，不能原样重跑；不能挂预测外滤波器或只拒绝新候选后沿unsafe旧B。材料只用因果估计，不宣称硬安全。
3. C做有限保存状态上的完整GPU horizon力序列优化、首力/全序列和CPU独立复算；修后接触输入、力参数化与可行集一致，报告全路径时延/覆盖。无新GPU物理，不重复局部矩阵凑显存，不热替换正式控制器。
4. F/N就绪后各自同W44 A/seed1原E30，实际可并行就并行。首任务前已知问题成组修完，普通接线/构建错误直接修。失败后在同轮根据新增证据修本范围内明确问题再以新身份推进；不两次失败就结束，不重复运行同一版本、同一输入的已定负结果，不换seed追成功、不参数网格/第三物理族/D8/旧9+3。没有可定位新改动则报具体阻塞。
5. 第一套通过原E30且全记录支持正常运动的内核可冻结继续，复用同身份前序，另一槽释放后开W44 B/seed2。逐case原E30→E60→E300→E600，原路线/材料/3m远端/回家稳定2s/5与10往返条件不变，不跨版本/seed/初态/workers借资格。已运行另一任务自然结束。
6. 现场25核：初期N≤10workers、F≤4核、C/装配≤8核、系统/其他≥3核；两N case保持首次E30冻结workers，初选10时10+10+2+3。数学库线程1，构建合计先-j6且计入共享配额。记录真实有效区间重叠和热段核时，不以affinity冒充使用率。
7. 只做改动必要的保存数据/同输入核验、正常构建与原任务验证，不新增全仓hash/mock/shape/import/smoke或重复旧探针。spec/build/runtime/backend/命令/actor/hold/终止/记录/协议必须接通，不只改名。
8. 保留全程500Hz轨迹、5000Hz实际接触/足速/力矩、材料双时钟、全视频及已安装策略/关键原件；按计划增加接触事件、E前后动作、任务残差与摩擦项。新PPO样本/更新/donor=0，W44 A/B完整checkpoint/resume保留。
9. 所有新后台deadline=null、wall_deadline_enabled=false、省略deadline-unix；无固定墙钟截止、到点kill或对话结束kill。原物理长度/失败条件、具体数值资源错误和用户停止有效。running如实记录。
10. GitHub直交，紧凑代码/结果先推，必要原件与全视频D57增量Release直传；串行整合最新main、不强推，回执不明先核远端。核commit/URL/size/digest后结束，不在用户电脑额外下载/复制/镜像/打包/归档，不自动删服务器被引用原件，不借电脑VPN/Clash/SSH转发。

最终分别报告实现、真实正常行走、最高原任务资格、材料记忆评价、GPU覆盖/收益、失败与未运行、实际并行、GitHub链接和续接点。计划发布不等于实验成功。

## 以下 W53 入口为历史

### W53 已完成两条原 E30，均未取得后级资格

更新：2026-11-17（Asia/Shanghai）。W53 已在包含 `1832ba0` 的最新 main 上实现并运行两条原 E30。N 恢复 R8/S3 完整运动内核，在材料前形成交替支撑和连续前进，最大 x=0.723845 m；6.4656 s 触发原材料主应变域限制（候选材料时钟 6.4658 s，|strain|=0.0201782>0.02），末身体高度 0.290389 m。F 真实卸载并前进，但落足晚 74–114 ms、支撑缺口和机身下降；3.120 s 的力 MPC 静态力矩约束出现明确不可行，末身体高度 0.200225 m，材料加载0。

两条有效物理启动均未通过 E30。另有两次零物理初始化错误，已分别定向修正并完整保留：N 缺生成的任务注册资源，F 权重数组 dtype。无第三物理控制族、无新 D8、无 seed2、无 E60/E300/E600；新 PPO/donor=0。N 的进展限于本次材料前运动，材料未知 predictor 未完成材料记忆收益评价。F 的同次失败矩阵证实摆动零反力行要求 0≥1.70025764 Nm，不是随机求解器故障。

C 对既有 W52 6,152 状态完成一次 FP64 GPU模型/阶段矩阵比较。已覆盖量误差约1e-15；CPU参考2.224 s，含CPU h与传输的GPU路径1.908 s，含初始化2.303 s；未建立在线收益，M/h/Jdot/WBC与完整horizon求解未迁移。所有新后台均无墙钟截止；实际任务按原物理/数值条件结束。原件与全视频已从D57直传Release，后续入口为现有W53 phase/结果；不要把下方形成时的计划文字当新启动授权。

[W53 实际结果](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w53/paired-results.json) · [执行状态](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w53/phase.json) · [N 实际分析](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w53/n-actual-analysis.json) · [F 实际分析](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w53/f-actual-analysis.json) · [GPU结果](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w53/task-c.json)

## W53 计划形成时的执行约定（历史，保留）
更新：2026-11-16（Asia/Shanghai）。审查基点 `5e036c6918ae72bb795c4b1b5be08c1e109ade32`。**W52 已完成负结果和发布；W53 仅已规划，尚未实现或运行。** 本次提交没有新增物理、native rollout、FD 或 PPO；下一轮按启动提示词执行明确的 W53 范围。

先读 [W53 计划](docs/S1_W53_STABILITY_PLAN.md)、[启动提示词](docs/S1_W53_START_PROMPT.md)、[项目记忆](docs/TERRAIN_MEMORY_PLAN.md)、[W52 本次审查](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/reviews/W52-review/README.md) 和 [机器交接](results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/reviews/W52-review/handoff.json)。本页下方 W51/W52 执行协议保留为历史，不能覆盖 W53 或重复启动旧任务。

## 当前必须继承的事实

W52 D2/r40 于 5.6716 s、D3/r41 于 6.6278 s 发生 floor–trunk 非法接触，材料加载均 0，原 E30 未启动。两次有效物理启动、零技术物理重启；后级未运行不是八次失败。真正参考尾部过期 0，命令读回正确，后台没有墙钟截止。首有效 S 约 5 mm 目标仍对应 native FR/RL 28.20/33.75 N：保存政策精确证实旧 B 的 reference/K/H 和支撑中心被保留，只加 qIK 差。不要把后期 K 尖峰、clip 或材料解释成已隔离的最初原因，也不要删偏置冒充已证修复。

C 的高度重建已经按实际 Agent XML 序列化精度修正至 8.88e−16，原排序不变；不是完整 GPU MPC，不再重做。W44 A/B checkpoint-014737 和完整学习 resume 保留，W45–W52 新 PPO 均为 0。

## W53 执行要点

1. 核最新 main、本地改动和具体 job/tmux/PID/物理时钟/配额，已有同身份有效工作则续接；隔离可写 build、输出和进程树，不重复启动、不宽前缀 kill、不动其他项目。
2. N 从冻结源码/pin/三补丁完整恢复 R8/S3 运动语义，接当前原 TM02 plant/任务和冻结 cap；原 2 Hz/.45/3 cm，支撑参考只在 Stand，保留明确的执行正确性适配。不能只改步高而保留整套当前 moving 控制包；历史刚地成功不继承新材料资格。
3. F 是独立接触力 MPC+WBC，统一身体、接触、足 p/v/a 和力矩；固定 2 Hz/.60/3 cm、.20 s swing，首任务前冻结起步和接触转换。原 PD60/5 接口必须表达完整命令，约束映射后输入及总力矩；不用旧 B 的 J/K/H 接管，不改原物理接触或材料判据。
4. N/F 同 W44 A seed1 各预声明一次原 E30，就绪者先跑，不新增 D8 或旧 9+3 矩阵。按计划选一个完整内核；所选同身份 seed1 E30 可直接作 E60 前序，另槽开所选 W44 B seed2 E30。各 case 原 E30→E60→E300→E600，不能借资格；两首轮都失败则交真实分阶段负结果，不临时加第三物理控制族。新 PPO/donor=0。
5. C 仅用已有 W52 状态一次有限遍历，做服务 F 的 FP64 Go2 模型/约束装配和同模型 CPU 对照，明确活动覆盖与含传输的收益；新 plant/native rollout/FD/PPO=0，不在线替换，不阻塞 N/F。
6. 25 核余量按 N≤10、F≤10、C/记录2、系统/其他3，最多两个重物理任务；数学线程库1，构建总上限先-j6。随正常 job 分段记 CPU/wall，不能以 affinity 冒充利用率，不另跑满载 benchmark。
7. 保留全程 500 Hz 轨迹、5000 Hz 实际接触/力矩/双时钟、材料和全视频，每次实际安装的完整 policy/参考/获选轨迹可追溯；按计划精简普通非赢家全 ring 重复写入，说明缺失边界，不补跑、不删历史原件。
8. 只做真实接线、构建及本改动必要验证，不新增全仓 hash/mock/shape/import/smoke 或重复旧保存问题。真实 spec/build/runtime/backend/命令/actor/hold/终止/记录/协议身份全部接通，不能只新增版本名。
9. 所有新后台 deadline=null、wall_deadline_enabled=false，省略 deadline-unix，无固定墙钟结束时间，无到点 kill，对话结束不杀后台。原物理长度、失败条件、明确技术/资源错误和用户停止仍有效；持续推进已授权阶段，running 如实记录。
10. GitHub 为交付处，紧凑代码/结论先推，必要原件和全视频 D57 直接增量上传 Release。短写串行整合最新 main、不强推，核 commit/URL/size/digest 后结束；不在用户电脑额外下载、复制、镜像、打包或归档。保留服务器被引用 checkpoint/resume/原件，不自动借电脑 VPN/Clash/SSH 转发。

## W51背景事实（历史，保留）

- 补充复算：修正D1在3/6/8s仍收到约.22m/s正向命令，实际速度近零；18份材料chunk及三份material-final全部空。W51当前障碍是起步/接触实现，不能归为任务命令为零或已加载材料失败。
- 新版本接线不能只改名字：runtime运动开关仅匹配r39，多处strict/记录/native身份/before_call/held使用显式旧版本集合；userdata[78:84]修复和W51 recorder依赖w51_fixed_policy合同字段。r40/r41与新合同需同步继承，避免重新丢掉原修复。D3隔离完整单分支工作区，统一提交；候选ring就绪后保存同次实际所选rollout/policy，不补跑记录。

- D0/r38 在 5.814s 原 body_fall，末 z=.118934m；它全部2907次held查询没有真正尾部过期，持续刷新仍会失稳。3.016s首目标硬clip，3.17s首次z<.28；明显PD超界始3.4614s；37.867rad最大Kδx是4.05s的后段极值，不是已证明的最初原因。
- 命令修正后的D1/r39完成8s，但最大x=.005452m、末x=-.012449m、末z=.288505m。4.3–8s四足承重100%、载荷切换0、策略更新0，是静站/微后退，不是正常步态。
- D1最后policy generation为4.2s，reference/K/H仍来自2.14s、参考截止2.49s，末龄5.51s；实际过期held为2755/4001（随后有积分口径2754/4000）。float32的covers=false不可直接算过期。
- 301份D1 IK已全部解析：650个“当前swing足×replan”快照中，360个的已保存剩余目标节点全部不高于平地，96个低于-1mm，已保存节点最深-3.570516mm；旧绝对C2减去当前名义高度/速度的接续式会取消抬脚。独立公式重建误差2.36e-16m，不能误读成650次物理失败。
- 301个S数值有效并作Q，299个J高于B；94次homotopy安装92次属于Stand，运动时仅2次。所读S native轨迹没有正常卸载；有向前但姿态/支撑较差的被拒候选，尚无J错拒正常步态的证据。PD支撑偏置确实保留，但去掉就能走尚未证实。
- 本轮3次D8启动=1个有效物理跌倒+1个诊断完成但不走+1个命令布线技术无效。首D1因userdata[78:84]未填而定向停止；继承463e91b修复，不把Connection refused归随机断网或deadline。两有效臂均未加载材料，原E30启动0，正式阶梯整链unrun，不套用W50八个blocked。
- 有效pair 14341 full rollout、2673288 transition FD、598194 risk FD、69070 plant子步；含技术尝试17647/3281904/726082/84670。新增PPO/donor/GPU物理0。
- C的114×176×113 FP64残差→22项J已完成，误差5.82077e-11、同问题比较全同；tensor峰43.45MiB、归约.104s，不是完整GPU MPC。MaterialSupportHeight state重建仍有9.00991e-6误差，活动分支覆盖有限。

## W52 冻结执行协议（已执行，勿重跑）

1. 核最新main、本地改动、D57具体job/tmux/PID/物理时钟与配额；已有同身份有效工作就续接，不重复启动、不宽前缀kill、不动其他项目。默认CPU树 `/root/autodl-tmp/MCP-RL-w42`、GPU树 `/root/autodl-tmp/MCP-RL`、环境 `work/envs/d57` / `work/envs/w41-mjwarp`，以现场为准。
2. 主D2（拟r40）仅修几何接续：从真实足位置/速度直接接固定原apex/touchdown，分段五次曲线，保留2Hz/.45/5mm/绝对相位、原锚点/落点。原swing=.275s、rise=.075s。apex从原phase求，不从observed_start重新计；不每20ms推迟apex，不clip高度伪造C2，不归零真实速度。
3. apex后仍落地的late swing、解析极值不可行等使S明确不可用，回正常B初始化/搜索，不停止plant、不重置步态。实际初始压入和微小负速度按既有IK尺度解释，不增加v>=0浮点硬门。复用301原快照做一次纯数学修后核对，不新增微物理准入。
4. S仍复制完整B、保留原raw支撑中心/feedback/metric/delta，追加qIK-qB_joint并走原native rollout；不顺带修改PD/支撑偏置/成本/步高/horizon/K裁剪/PPO。D2有效S作Q、一个first-valid backward与原9alpha，所有安装仍按原risk/J严格比较全局B。较差S可用于搜索，不能强制安装。
5. 第二组10核可用时并行D3（拟r41）：相同曲线，S有效时B/S各自一个独立first-valid方向与9alpha，同epoch冻结输入，各自k/K/H/regularization/provenance，统一原comparator选。S无效只单B。每job总worker10，不增加不受配额的server；D2通常≤21、D3≤30full rollout/epoch，FD另计，不能声称等计算预算。
6. D2/D3各一次原evaluation t=0→D8，同W44 A/seed1 checkpoint-014737、归一化/确定actor/完整初态。保留原2s Stand和物理提前终止，正常plant/独立native/RPC/query/hold/因果observer；D8 qualification_usable=false，不拼接E30。真实spec/patch/prepare/runtime/service/server/recorder全部接通，ABI变化正常重编。
7. 记录三窗实际卸载/落脚/支撑交换、身体稳定/前进/非足力、raw/clip/QP/物理PD、policy与reference/K/H两种年龄，S几何与native足轨迹差及分支来源。保存实际全时段视频和关键B/S/Q/IK/候选对象；不为满8s重跑。
8. D2按原规则自然结束D8、完整读取实际轨迹后确有持续正常支撑推进，才优先冻结简单D2，不要求D3也成功。D3尚运行可自然完成，D2可用释放10核先开原A E30，另组释放再B；任何时刻最多2个重native job，正式机制冻结后不再切换。只有D3有实质效果才读完后选D3。两者都差就交真实负结果，不临时叠加方法或换seed追成功。
9. 选定后原A seed1/B seed2各一次独立E30，逐case原E30→E60→E300→E600；原路线、材料加载、3m目标、完整观察、60s完整往返/回家稳定2s、300/600的270/540s路线期限内5/10往返不变。失败仅blocked本case后级，不借他例资格。W44全学习resume保留，新PPO/donor0。
10. 第三线C不阻塞CPU、0新GPU物理；仅用已有原件定位并修正MaterialSupportHeight重建误差及必要FP64比较，真实活动分支/缺字段如实列出；不填零、不新开原episode补档、不重跑已完成归约/F1/L/F2凑显存，GPU不正式安装。
11. 现场25核余量按10+10+2+3，数学线程库1，构建先-j6，隔离可写build和进程树，尊重其他任务。随真实job记录可得user/system核时、CPU/GPU占用和显存，不做额外benchmark，不用affinity冒充满载。
12. 只做本改动和真实入口必要核验；不新增全仓hash/mock/shape/import/smoke或无信息防御性轮次，不重跑旧保存问题、错误bridge/40ms/GPU探针。几何校验不可用不是一次新的实验失败。

## 后台与交付偏好持续有效

**所有新后台deadline=null、wall_deadline_enabled=false，省略deadline-unix；无固定墙钟完成时刻、无到点kill、对话结束不杀后台。** 物理任务时长与原失败条件、明确技术/数值/资源错误、用户停止、单次网络timeout和有限科学工作量保持。running如实记录，不无限重试。

紧凑Git先推，必要原件和全时段视频D57直传增量Release；短写串行合并最新main、不强推，回执不明先核远端。commit/URL/size/digest核实后结束，**不在用户电脑额外下载、复制、打包、镜像或归档**。服务器仍被引用的科研原件/checkpoint/resume/视频保留，不自动删除；仅用已授权服务器网络，不自动借电脑VPN/Clash/SSH转发。

最终分开报告实现、正常步态/推进、原任务资格、材料记忆收益和GPU覆盖；给真实工作量、技术/物理/任务目标失败及blocked/未运行、GitHub commit/资产与续接点。计划发布不等于实验成功。
