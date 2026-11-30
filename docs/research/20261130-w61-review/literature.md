# S1 相关论文方法核查：2026-11-30

这是配套论文方法核查，不是 S1 仓库实测报告。下述“论文事实”来自列出的正文、作者项目或官方仓库；“S1 建议”是据此提出的待验证研究设计。没有把作者平台的成功率、速度或硬件吞吐量当成 S1 的已有结果。

## 1. Residual MPC: Blending Reinforcement Learning with GPU-Parallelized Model Predictive Control

- 年份/出处：2025-10-14 arXiv 2510.12717；T-RO 2026, DOI 10.1109/TRO.2026.3721669。
- 正文：https://arxiv.org/html/2510.12717v1
- 论文事实：使用单次 SQP 的 RTI、ADMM QP、Ruiz 缩放和 cuDSS 分解，把 kinodynamic MPC 放入 PPO 训练环；2048 并行环境。最终选择关节位置残差经 PD 变成残差力矩，再加 MPC 力矩，避免直接依附发散的 MPC 关节目标。残差初始应很小。接触切换前残差更活跃，可能与 MPC 力矩相反；论文以二者范数比、余弦夹角解释作用。训练样本效率改善不等于墙钟变快：文中 1000 PPO 次迭代残差耗时 3–4 h，纯 RL 约 30 min。
- 已读：III 求解与并行化、IV 混合策略/训练、V 消融与残差分析。作者主页只有 Paper/Video；未核实到完整官方 Residual MPC 训练仓库，不能把 CusADi 或第三方课程复现当整套官方代码。
- S1 建议：冻结稳定控制器，比较现有残差接口、零影响初始化、残差增益及接触阶段；画 MPC/PD/RL 分量、饱和前后力矩、夹角和滑移，定位联合控制为何互相抵消。不能只比较累计奖励。

## 2. RL-Augmented MPC for Non-Gaited Legged and Hybrid Locomotion（AugMPC）

- 年份/出处：2026，arXiv 2603.10878；官方仓库列 RA-L DOI 10.1109/LRA.2026.3675839。
- 正文：https://arxiv.org/html/2603.10878v1
- 官方：https://github.com/AndrePatri/AugMPC
- 论文事实：SAC 高层输出速度命令和各足的瞬时飞行相位注入指令；低层全身逆动力学 iLQR 接管连续控制。未来注入节点越近，反应越快但 RTI 更易不可行。策略频率/动作重复次数不当会收敛成原地不迈步。控制解有计算延迟，执行前一解第二节点作补偿。训练分为 CPU MPC 子进程、GPU 仿真与学习，共享内存同步；不是全 GPU MPC。机器人/接触模式不同需要分别评测。
- 已读：IV–VII；官方 README 的层次接口、CPU/GPU 架构和非平地扩展。当前软件还支持 PPO，论文实验采用 SAC。
- S1 建议：作为独立步态分支，先让调度器学“何时抬哪只脚”和受限的抬脚高度/持续时间，保留低层基线。测接触计划与实际接触的混淆矩阵、迟到/早到、相位连续性与计算延迟。直接把频率当普通超参数扫可能遗漏 MPC 的状态与阶段记忆。

## 3. Primal-Dual iLQR for GPU-Accelerated Learning and Control in Legged Robots

- 年份/出处：2025 预印本/录用；RA-L 2026 卷期，DOI 10.1109/LRA.2025.3632610。
- 正文：https://arxiv.org/html/2506.07823v2
- 官方：https://github.com/iit-DLSLab/mpx
- 论文事实：JAX 多重打靶、primal-dual KKT 与 associative scan 并行化时间维；并行评估十个线搜索步长，用约束违反量/代价过滤选择。论文多用 Go2、N=50 评价，但全身模型短 horizon（<80 节点）可被 CPU Crocoddyl 超过，传输与 GPU 开销重要。当前仓库区分软代价 barrier 与 interior-point 求解器，不能把所有版本都称作硬约束 MPC。
- 已读：II 算法、III 模型、IV 时域/状态/批次性能；官方 solver 矩阵。
- S1 建议：GPU 改造单独做固定输入轨迹批测，报告数值误差、可行率、p50/p95/p99 求解延迟、端到端 steps/s、编译时间和 VRAM；只有吞吐和行为同时合格后才用于训练。优先并行环境/候选，不能仅把现有串行循环搬 GPU。

## 4. Real-Time Whole-Body Control of Legged Robots with Model-Predictive Path Integral Control

- 年份/出处：ICRA 2025，arXiv 2409.10469。
- 正文：https://arxiv.org/html/2409.10469v1
- 官方项目：https://whole-body-mppi.github.io/
- 官方代码：https://github.com/jrapudg/RTWholeBodyMPPI
- 论文事实：MuJoCo 全身 rollout，MPPI 对少量三次样条控制点采样，以降低直接采样整个动作序列的维度。Go1 实机在桌面 CPU 上运行 100 Hz，0.4 s horizon、30 个样本；关节目标交给机载 PD。论文包含粗糙地形、攀箱和推箱；强调有限 horizon 的短视与物理模型误差，并提出在线估计接触/摩擦。
- 已读：III 控制表示、IV 硬件与消融、V 局限。所谓实时是特定参数和外部工作站条件。
- S1 建议：作为独立控制器/热启动候选，不与 iLQG 同时整体重写。先用同一状态、同一动力学和同一代价比较样条候选是否能恢复失败接触；有收益再让 RL 学候选分布/终端价值。

## 5. Full-Order Sampling-Based MPC for Torque-Level Locomotion Control via Diffusion-Style Annealing（DIAL-MPC）

- 年份/出处：ICRA 2025，arXiv 2409.15610。
- 正文：https://arxiv.org/html/2409.15610v1
- 官方：https://github.com/LeCAR-Lab/dial-mpc
- 论文事实：把 MPPI 看成单步扩散分数更新，引入轨迹层与动作时域层双重噪声退火，兼顾搜索范围与近端精度；不是预训练扩散策略。Go2 实机使用 4090、2048 rollout、20 步/0.4 s horizon、50 Hz；低层 200 Hz，并用动捕真值。附录明确为加速仅保留足端碰撞，屏蔽其他连杆碰撞。不能用它给全身碰撞场景的鲁棒性背书。
- 已读：III 方法、IV 比较、附录硬件/仿真配置。
- S1 建议：可为 GPU 大范围搜索分支提供退火候选和 warm start，必须在 S1 完整碰撞模型下重测；躯干/小腿非足接触不能因追求更好视频而关闭。

## 6. Whole-Body Inverse Dynamics MPC for Legged Loco-Manipulation

- 年份/出处：2025 预印本，RA-L 11(1), 2026。
- 正文：https://arxiv.org/html/2511.19709v1
- 官方：https://lukasmolnar.github.io/wb-mpc-locoman/
- 代码：https://github.com/lukasmolnar/wb-mpc-locoman
- 论文事实：Pinocchio/CasADi 全身逆动力学 + Fatrop，把运动与接触力放在统一预测层；前端细、远端粗的几何时间网格。异步执行时对近期节点插值，前馈加 PD。文中只在近端执行节点保留力矩约束。硬件接触迟到引起速度尖峰，电机摩擦/转子惯量未建模；部分末端力任务无实测力核验，不能等同精确力跟踪已证实。
- 已读：IV 约束/时间网格、V 实现、VI 硬件差异。
- S1 建议：WBC 分支先核对动力学、接触 Jacobian、符号和力矩执行链的一致性，再比较统一逆动力学或接触一致投影；同时记录计划力、实际足力、力矩及接触时差。这比再叠一个反馈环更容易解释收益。

## 7. SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model

- 年份/出处：CoRL 2026；arXiv 2610.28480。
- 正文：https://arxiv.org/pdf/2610.28480
- 官方：https://supermimic.github.io/ ，https://github.com/HybridRobotics/supermimic
- 论文事实：每轮先仿真采样，按实际执行动作存 replay，再以 8 步自回归窗口拟合模型；固定模型权重后做 H=32 的可微想象策略更新，critic 承接时域以外价值，软生存概率处理终止。模型显式条件化摩擦、校准偏移和质心等模拟上下文。它没有自动辨识未知材料。H 越长不一定越好；H=128 的耗时和最终回报在消融中更差。
- 已读：方法 §3、世界模型/critic 消融 §4.2–4.3、附录网络/算法/超参；官方 README。
- S1 建议：先在稳定/失败接触数据上做 1/8/32 步状态、接触、终止误差分解，再检验策略梯度是否提高真实仿真回报。WM 永久冻结、只拟合一步、把意图动作当已执行动作、跨 reset 拼窗口都会偏离该思路。S1 的适配不能称官方原样复现。

## 8. Mastering Diverse Control Tasks through World Models（DreamerV3）

- 年份/出处：Nature 640, 647–653 (2025)，DOI 10.1038/s41586-025-08744-2。
- 正文开放归档：https://pmc.ncbi.nlm.nih.gov/articles/PMC12003158/
- 官方：https://github.com/danijar/dreamerv3
- 论文事实：RSSM 随机潜状态、想象 actor–critic；symlog、奖励/价值 two-hot 分布、KL balancing、free bits、1% uniform categorical mixing 与回报尺度归一化，改善跨任务稳定性。消融显示这些措施对任务的作用不同。多任务基准成功不等于已经处理 S1 的刚性碰撞和实时控制约束。
- 已读：world-model 与 actor–critic 方法、robustness 消融和基线设置。Nature 网页直开重定向受阻，读取其 PMC 完整开放版本。
- S1 建议：借鉴归一化、终止建模和更新尺度控制；暂不把现有全部控制器替换为 Dreamer。先证明统一标度减少价值发散/梯度异常，再引入视觉 RSSM。

## 9. TD-MPC2: Scalable, Robust World Models for Continuous Control

- 年份/出处：ICLR 2024，arXiv 2310.16828。
- 正文：https://arxiv.org/html/2310.16828v2
- 官方：https://www.tdmpc2.com/ ，https://github.com/nicklashansen/tdmpc2
- 论文事实：无需重建观测的潜空间世界模型，MPPI 短时域规划 + 终端 Q + 策略先验；默认 H=3、512 候选、24 策略先验候选。SimNorm 分组 softmax 稳定潜状态，5 个 Q 网络与随机取二最小目标抑制价值偏差。重用上一规划作 warm start。原论文覆盖仿真任务，不能据此宣称足式接触约束保证。
- 已读：§3 方法、梯度稳定性附录 G、实现附录 H。
- S1 建议：学习终端价值/候选提议可先于端到端视觉世界模型；比较同预算下“固定规划器 + 学习终端价值”和“固定规划器 + 纯延长 horizon”。不要用训练奖励改进替代真实接触可行性。

## 10. NeuralActuator: Neural Actuation Modeling for Robot Dynamics and External Force Perception

- 年份/出处：RSS 2026，DOI 10.15607/RSS.2026.XXII.159；arXiv 2607.11734。
- 会议信息：https://roboticsproceedings.org/rss22/p159.html
- 官方详细实现：https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/main/NeuralActuator/README.md
- 论文/实现事实：历史 Transformer 输入位置命令、电流、本体与执行器遥测，预测等效力矩、三维末端外力、接触门控和一个关节工况。力矩头由可微仿真轨迹损失训练，外力/门控/工况另有直接标签。默认等效力矩可能吸收外载荷，不等同物理电机力矩辨识。官方实现刻意禁用接触求解来保持长时域梯度平滑；不证明足式接触动力学已解决。
- 阅读范围：RSS 官方条目及完整官方 README 的方法、耦合消融、数据采集、接触讨论。40 MB 论文 PDF 被检索工具大小限制拒绝，HTML 未成功，不能声称已读论文全文。
- S1 建议：执行器残差与地面摩擦辨识分开建模/标记；有实机遥测或可验证仿真执行器偏差后再做此支线，不能把所有误差塞进 PANN 后称材料参数已恢复。

## 可整合到下一轮的研究设计（以下为建议，不是论文既有结论）

1. 冻结一个确有复现证据的 baseline（代码、配置、权重、资产及评测集合一起冻结）。训练/开发分支不改基线目录。是否就是 w59，必须由实际仓库评测决定。
2. 所有模块使用同一基线、同一任务分层、同一可追溯随机种子。将错误分为执行/数值错误、物理失败、目标未完成；不能将“进程结束”或“存活 600 s”自动等同“按命令完成行走”。
3. 六条工作线可以并行开发，但同一张 GPU 依据真实吞吐动态安排：CPU 独立评测/视频、残差接口、步态与接触、辨识/WBC、WM、GPU solver。大训练共抢一张 GPU 不等于高效。
4. 先做有诊断价值的分层实验：平地命令跟踪、转向、低摩擦、参数扰动、接触迟到/早到、推力、非平地。记录整回合成功率、距离/速度误差、姿态、非足碰撞、支撑足滑移、力矩饱和、接触时差和控制延迟。
5. 合并顺序由可信测量、研究假设与接口兼容决定：先明确各模块相对冻结基线的独立结果，有依据的预注册二模块交互不要求每个模块单独正收益。若 A 单独好、B 单独好、A+B 差，应先定位接口/时标/梯度冲突，不继续堆模块。实际执行以仓库最新 W61/后继合同为准，本文不能另立一套泛化研究门槛。
6. WM 对多步误差、接触切换与终止预测单列验证；策略优化使用固定模型快照，回真实物理引擎验证。输出“想象回报上升但实测下降”的反例而不是删掉。
7. 不设任意后台墙钟超时；任务依据预定实验预算、收敛/失败条件与资源状态结束；中断从可复现检查点恢复。唯一 docs/S1_DAILY_WORKLOG.md 记录目标、命令、commit、配置、数据量、状态、失败、证据、资源与下一项依赖。

## 使用文献的归因边界

这些论文的共性是明确拆分控制层职责、保持执行链可解释、处理接触切换/模型偏差并核对真实闭环收益。把 MPC、PPO、PANN、WM 和视觉同时启用，本身不构成论文已证明的联合改进。可提出的新问题是：接触/执行器/材料不确定性下，怎样让学习残差和预测控制共享状态、约束与更新时标，并在长时闭环中保持任务完成率；具体创新需根据 S1 当前证据选择。
