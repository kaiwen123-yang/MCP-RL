# W62 → W63：材料历史、真实接触决策与执行闭环的定向文献复核

日期：2026-12-03，Asia/Shanghai。仓库阅读基点：`0d796efd9564fd4a23cf747a69b543e09e376116`。本稿为独立文献审查与方法建议，供主审整合；没有修改仓库、启动实验或操作现场进程。

## 1. 本次审查回答什么

W63 值得推进，但需要推进**可证伪的方法假设**：在同一个真实 world-cell 上，前足留下的材料状态能否帮助后续足选择位置、时机与载荷；在线辨识能否改善决策时真正未知的未来；这些差异能否穿过 MPC、力分配、WBC 和执行器，最终改善实际运动。仅增加回放长度、神经网络规模或 GPU QP 吞吐量，都不能单独回答这个问题。

先继承主审最新证据修正，避免文献被用于支持错误前提。以下数字来自主审传入的仓库复核，并非本分工重新统计，最终应与主审证据路径绑定：

| 当前证据 | 对 W63 研究设计的约束 |
| --- | --- |
| 旧 W61 的 0.76 s、zero-crosshistory 数据上，NNLS 约 0.47–3.19 N，低秩神经模型约 5–20 N；最新 16 s registered、同边界重构则 NNLS 约 13.24 N、神经模型约 8 N | 不能预先宣布 NNLS 全胜。要同信息、同支持集、同物理边界、同预测任务配对。 |
| 最新 8 ms 前瞻约 50–56 N，hold-last 约 11.7 N | 当下关键是因果前瞻与强朴素预测，重构拟合优劣不能代替它。 |
| F simultaneous 9/24、independent 8/24；唯一新增 overlap 约 0.289 mm²，跨过零阈值；cost 差约 0.417，其中约 0.4167 来自 10/24 机制罚分 | 需要连续接触量、真实载荷和拆分后的任务代价，不能把阈值翻转写成联合学习已产生稳定协同。 |
| D 的全部 10 项 combined 均未进入材料区，终止为 4 项 body_fall＋6 项 invalid_contact；D 共 7 项技术失败，其中 5 项硬不可行全部发生于 delay，另 2 项 LP 可行但未收敛分别发生于 load B 和 delay A | 分开身体跌落、无效接触、QP 硬不可行和可行但未收敛；不能由一类失败推断另一类原因。最终分类以主审 code_audit.md 为准。 |
| C 权重 1e-4 是旧正则 1e-5 的十倍；GPU 43–48×来自约 3.8 万 QP 离线批处理，排除 assembly，CUDA 用时约 43–48 ms | 权限大小由闭环响应判断；吞吐提升不能换算成 2 ms 在线控制资格。 |

本轮读了最新 `AGENTS.md` 当前入口及 W62 研究计划的方法、并行与执行约束。原有工作流仍然成立：按自然科学预算推进、保留有效旧身份合同、六线研发与实测物理池并行、直接 GitHub 交付、详细日记；控制循环的单次实时预算与“给后台任务设置完成时间”是两种不同约束。

## 2. 检索与实际阅读范围

采用主要来源：作者论文正文、正式论文集、作者项目页和官方代码入口；通过 system1 检索覆盖 2026 年最新工作，选择 11 篇。没有将搜索摘要当作方法精读。日期按当前可核实版本标明，预印本和工作坊没有升级为已接收主会论文。

下面每条分别记录论文做了什么、可以借用什么、不能借用什么；之后的 W63 设计是本稿建议，不是这些论文已经验证的结论。原始 PDF/HTML 在本次临时审查中读取；不在仓库复制论文全文。主要来源、版本、阅读范围与下载摘要见 `literature_sources.json`。NNLS 的本地下载命中验证页面，正文通过 PMC 网页读取；该验证页面不算论文。

### P1. Rosenkranz 等，2024：物理增强黏弹性本构

[Viscoelasticty with physics-augmented neural networks: Model formulation and training methods without prescribed internal variables，arXiv 2401.14270v1](https://arxiv.org/html/2401.14270v1)

**已读**：§2 广义标准材料；§3 势函数与隐式积分；§4 训练；§5.1 参考材料/数据、§5.2 实验及 §6；另查公式 29 的原始数学标记、表 1。附录架构未完整逐条审计。

**实际方法与边界**：用受约束网络表示自由能和耗散势，以 Biot 方程推进内部变量。辅助 LSTM 在训练时接收应力标签，训练后丢弃；部署使用势函数与隐式求解。参考数据是小应变合成黏弹性，单个 Maxwell 型内部张量、应变分量限制在 ±2%，采样间隔约 0.03–0.07 s。它支持“物理结构约束＋无需提供内部变量标签”的建模思路，未证明任意足地接触、在线未知初态恢复、跨足 world-cell 记忆或机器人闭环有效。公式 29 与表 1 的记号问题及自由恢复推导见第 3 节。

### P2. Stankiewicz 等，2023：非负松弛谱恢复

[On Recovery of a Non-Negative Relaxation Spectrum Model from the Stress Relaxation Test Data，Polymers 15(16), 3464](https://pmc.ncbi.nlm.nih.gov/articles/PMC10457811/)；[DOI](https://doi.org/10.3390/polym15163464)

**已读**：§2 线性黏弹性、非负基函数与识别任务；§3.1–3.4 双对偶/正则化；§3.7 算法方案；§3.10.2–3.10.3 数值例子，结论相关部分。没有逐一验证附录证明。

**实际方法与边界**：正基函数展开、非负系数最小二乘和系数范数平滑约束，用于线性非老化、等温材料的松弛谱反演。作者指出有限加载斜坡需要修正；谱反演病态，松弛曲线拟合好仍可能丢失双峰结构。论文使用的连续谱基函数不等于常见固定对数 Prony 网格；下文 NNLS 网格设计是工程适配。可借用物理非负性与正则化，不能据此认定真实非线性接触必为 NNLS 所胜，也不能把可拟合谱解释为已唯一辨识材料。

### P3. Aoki 等，2026：任务导向的残差动力学主动学习

[Task-Oriented Active Learning of Residual Dynamics for Model Predictive Path Integral Control，arXiv 2609.19378v1](https://arxiv.org/abs/2609.19378)；[正文 PDF](https://arxiv.org/pdf/2609.19378v1)

**已读**：正文 §I–VII，公式 1–29、表 I–IV 和讨论。

**实际方法与边界**：候选轨迹的早期观测点 (p) 通过 GP 协方差降低后期查询点 (q) 的不确定性，单点项为 (Sigma(q,p)^2/(Sigma(p,p)+sigma_n^2))，再按任务相关性加权。实验是已知地形类别/坡度图的平面车辆，噪声自由的被控对象与残差标签，控制约 20 Hz；没有采样未来观测后重新优化动作，因此是信息价值近似，不是完整贝叶斯双重控制。可借用“探测是否帮助后续重要接触”的目标与同预算消融，不能借用成黏弹性跨足记忆或实机安全的证明。

### P4. Aoyama 等，CoRL 2025：Poke and Strike

[Poke and Strike: Learning Task-Informed Exploration Policies，论文集入口](https://proceedings.mlr.press/v305/aoyama25a.html)；[论文 PDF](https://raw.githubusercontent.com/mlresearch/v305/main/assets/aoyama25a/aoyama25a.pdf)；[作者项目](https://marina-aoyama.github.io/poke-and-strike/)

**已读**：§4.1–4.5 方法，§5.1–5.4 实验，§6；长附录未完整阅读。项目页 Code 是禁用的 `#`，没有核实到可用实现。

**实际方法与边界**：先训练带真实物理参数的任务策略，再以任务性能对参数误差的敏感度制定探测奖励；在线交替更新探索策略与 LSTM 参数估计器。集成的预测均值/协方差用于决定何时结束探测。切换阈值来自成功试次不确定性的经验分位数，非覆盖率保证；敏感度模型还近似各参数误差独立。对象参数在一回合内固定，任务为探测后的一次操作。可借用“何时停止探测由任务需求决定”，不能直接替代行走过程中持续变化的局部材料状态观察器。

### P5. Jiang 等，IROS 2026：PSANE

[Proprioceptive Safe Active Navigation and Exploration for Planetary Environments，arXiv 2603.08905v2](https://arxiv.org/html/2603.08905v2)

**已读**：§II–III 方法、§IV 全部实验/计算性能、§V 讨论。

**实际方法与边界**：接触力—深度估计贯入阻力、映射到滑移风险，空间 GP 结合 Lipschitz 界形成连通安全区域，前沿选择平衡进展与扩展机会。评估采用由实测月壤参数配置的 Chrono，两个环境、每项三次；尚未实机验证完整导航。实验 Lipschitz 常数来自真值梯度，不能照搬成未知材料的安全证书；其空间风险模型也没有黏弹性历史状态。适合借用“共同估计器/控制器，仅改变决策层”的受控消融。实现时需复核公式 4、Algorithm 1 与邻近文字对扩展半径所用上下置信界的差异。

### P6. AugMPC，2026：非周期接触计划与动作时机

[RL-Augmented MPC for Non-Gaited Legged and Hybrid Locomotion，arXiv 2603.10878v1](https://arxiv.org/html/2603.10878v1)；[AugMPC](https://github.com/AndrePatri/AugMPC)；[IBRIDO](https://github.com/AndrePatri/IBRIDO)

**已读**：本轮重点重读 §IV-B–D、§V 观测/动作、§VI 并行和 §VII 频率消融；此前已有正文审查。本轮没有重新审计两个仓库全实现。

**实际方法与边界**：SAC 输出 twist 与逐足飞行相位注入，固定注入节点 (i^*) 在反应延迟与 RTI 可行性之间取舍；用旧解第二节点补偿一次求解延迟。观测包含 MPC、阻抗控制和动作历史。策略频率不当会学成站立；MPC 用 CPU 进程并行，仿真/学习使用 GPU。可借用可达的事件时机、内部控制上下文与显式延迟补偿。其 Centauro 等平台的非周期动作不证明材料记忆；也不要求本项目把 PPO 换成 SAC。

### P7. Han、Kim，TRO 2026：ContactFlowFilter

[Mixture of Flow Matching and Particle Filter for Proprioception-Based Online Contact Estimation，DOI 10.1109/TRO.2026.3723975](https://doi.org/10.1109/TRO.2026.3723975)；[作者 PDF](https://arxiv.org/pdf/2610.29568v1)；[作者项目](https://seowookhan.github.io/SeoWookHan/projects/1_contact_flow_filter/)

**已读**：§IV-B/C 接触与测量模型、§V-C–E 双采样/事件管理、§VI 实现、§VII 相关实验及 §VIII；没有逐项复现所有网络消融。

**实际方法与边界**：粒子滤波维持时序、多模态接触位置，flow matching 提供高信念区域新粒子，接触力由解释外力矩/基座扳手的 QP 得到。实验为 Franka、至多双接触，使用关节扭矩与基座 F/T。主环单/双接触约 0.69/2.69 ms，flow 另需约 2.57 ms 且异步供最新可用样本；不能相加前忽略样本年龄。模型约 1810 万参数，训练数据规模很大。可借用接触模式概率和时间连续性；未证明 Go2 无基座 F/T 的可观测性、Orin 时延或地面材料状态识别。

### P8. Jung 等，2026：LLA-MPPI

[LLA-MPPI: Rapidly Adaptive Whole-body Control of Legged Robots with GPU-Accelerated Parallel Simulations，arXiv 2610.10465v1](https://arxiv.org/abs/2610.10465)；[PDF](https://arxiv.org/pdf/2610.10465v1)；[项目](https://lla-control.github.io)

**已读**：§III 公式 3–11、§IV 实验设计、模型对照/硬件、表 I/II、窗口消融与 RL 对比。

**实际方法与边界**：GPU 同时计算模型库对实测上一状态/已执行输入的一步预测，滑动窗口误差和滞回选择模型；CPU MPPI 用选中模型规划，二者异步。强调无激励时保持原模型，所有测试条件在候选库范围内。Go2 实验借助 OptiTrack，控制平均约 17.60 ms，不是 2 ms。加权动作仍满足输入盒约束，不自动保证扭矩/接触约束。可借用模型版本冻结、滞回与激励门槛。项目入口未提供已核实的 2026 全实现；旧 LLA-MPC 仓库声明是 IROS 2025 版本。

### P9. Zhang 等，2026：SmoothedTurboMPC

[Efficient Learning of Differentiable MPC Policies on the GPU via Smoothed ADMM and First-Order Reinforcement Learning，arXiv 2611.09937v1](https://arxiv.org/html/2611.09937v1)；[官方代码入口](https://github.com/ToyotaResearchInstitute/turbompc)

**已读**：§II–V 方法/实验、§VI、附录 A 松弛 KKT；附录 B 未完整检查；核实代码入口，未运行或全面审计实现。

**实际方法与边界**：SQP 内精确保留 log barrier，ADMM 用光滑逐元素 prox；IFT 灵敏度依赖收敛、精确 Hessian 和正则性。训练允许额外不等式松弛；正 split slack 本身不保证中间 primal 迭代可行。基准单批 CPU acados 约快两倍，1024 批 GPU 约快 13.9 倍；是指定硬件/小状态赛车模型，不能换算项目控制周期。SHAC 复用 rollout 求解数据，联合学习动力学与代价、接触扩展仍列未来工作。可借用批求解、计算复用与分清截断算法梯度；不可借用其软约束去放松执行器硬限。

### P10. Kamohara 等，2026：GM-Loco

[Learning Terrain-Adaptive Humanoid Locomotion on Granular Terrain，arXiv 2609.10286v1](https://arxiv.org/abs/2609.10286)；[正文](https://arxiv.org/html/2609.10286v1)；[作者项目](https://humanoid-gm-locomotion.github.io/HUMANOID-GM/)

**已读**：§III 3D RFT 公式、§IV 教师学生/实现、§V 仿真与实机、结论。当前按预印本处理；项目显示 Code Coming Soon。

**实际方法与边界**：3D RFT 对足部表面积分，产生方向耦合、与深度相关的接触扳手。特权教师通过 VAE 表示材料强度，学生以本体历史、动作/潜变量模仿和 PPO 学习适应。4096 并行环境，策略 50 Hz、底层 200 Hz；有 G1 颗粒地形硬件实验。可借用结构化低维材料量、教师学生信息边界、不同地面模型的交叉评估。材料强度标量不是黏弹性松弛谱；颗粒塑性与恢复性不同，方法未验证持久 world-cell 记忆。

### P11. Liao 等，2026：LLA-MPC on Embedded Hardware

[LLA-MPC on Embedded Hardware: Rapid Adaptive Control with Thousands of Parallel Models，arXiv 2610.03616v1](https://arxiv.org/abs/2610.03616)；[PDF](https://arxiv.org/pdf/2610.03616v1)

**已读**：正文 §I–IV、公式 1–15 与三个实验。论文为 IROS 2026 相关工作坊，不写成主会完整论文。

**实际方法与边界**：F1TENTH 七维单轨/Fiala 轮胎模型，四个未知参数；JAX 一步模型库筛选＋acados MPC。Orin Nano CPU 可处理 5000 模型，GPU 约 15000 以上、40 Hz；误差窗口 60 个 transition，即约 1.5 s。式 15 的 H 项误差逐项使用实测状态，是多次一步误差的和，不是自由滚动 H 步预测。状态/输入限制采用可罚 slack。它提供嵌入式模型库路线，不能证明 Go2 全身 MPC 500 Hz、硬执行器可行性或复杂世界模型同等吞吐。

## 3. Rosenkranz：零态自由恢复极点到底是什么

### 3.1 必须先区分边界问题

论文的热力学结构可写成 σ=∂ψ/∂ε、∂ψ/∂z+∂φ/∂ż=0。应力松弛实验固定总应变，自由恢复则在卸载之后满足给定的零外力边界，允许应变变化。两者不是同一状态矩阵。

以下为本稿在**均匀、完整零应力、局部平衡附近**的推导，不是论文报告的自由恢复实验结果。取二次近似：

\[
\psi(\epsilon,z)=\frac12\epsilon^T A\epsilon+\epsilon^T Bz+\frac12z^TCz,
\qquad \phi(\dot z)=\frac12\dot z^TD\dot z.
\]

其中 (A) 可逆，(D\succ0)，且总自由能 Hessian 在所用子空间满足稳定性条件。完整零应力边界给出

\[
\epsilon=-A^{-1}Bz,\qquad
\dot z=-D^{-1}(C-B^TA^{-1}B)z.
\]

因此自由恢复率来自 (D^{-1}(C-B^TA^{-1}B)) 的特征值；固定应变松弛的齐次率来自 (D^{-1}C)。若 Hessian 只有半正定性，零模态可能留下永久/不可辨别分量，不能直接声称所有状态指数回零。

对论文的平衡弹簧＋一个 Maxwell 支路，并**另行假设实现采用 (V(0)=V_0)**，表 1 参数给出如下条件计算：

| 通道 | 固定应变松弛率 / 时间常数 | 完整零应力自由恢复率 / 时间常数 |
| --- | --- | --- |
| 体积 | (K_{ov}/\eta_K=2.5\,s^{-1})，0.4 s | (K_{eq}K_{ov}/[\eta_K(K_{eq}+K_{ov})]=0.833333\,s^{-1})，1.2 s |
| 偏量 | (G_{ov}/\eta_D=3.5\,s^{-1})，约 0.285714 s | (G_{eq}G_{ov}/[\eta_D(G_{eq}+G_{ov})]=1.05\,s^{-1})，约 0.952381 s |

这解释了为什么不能用固定应变松弛的指数，直接决定“等多久后旧足印已经恢复”。上述值也不是 W63 的现成等待时间：它们只是指定参数、指定边界、指定零态黏度解释下的局部尾部。

### 3.2 原文歧义与项目适用域

原文公式 29 显示为 (V=(1-o)V_0\exp(-\|\sigma^{ov}/a\|^b)+o)，最后将标量加到四阶张量的记号需要解释；表 1 黏度单位也有印刷疑点。本稿不擅自把它改为整个括号乘 (V_0)，所以前表明确使用条件 (V(0)=V_0)。最终应报告仓库实际构造的 (V(0))、张量/Voigt 约定以及卸载边界，再计算项目的 Jacobian。

此外，真实地面局部表面零牵引，并不意味着整个受约束材料体的每个应力分量为零。侧向约束、底面约束、接触几何和应力重分布都会改变自由恢复算子。如果项目使用一维端口模型，必须针对其真实端口和消去变量重新做 Schur 补；如果存在空间耦合，应在线性化后的完整空间系统上求可观测衰减模态。有限幅度下黏度依赖应力，也不能由一个零态时间常数概括完整非线性恢复。

建议把三个对象分开保存：`fixed_strain_relaxation`、`traction_free_local_recovery`、`actual_contact_port_recovery`。记录公式、单位、边界、零态 Jacobian、数值扰动范围与观测端口。无须为这个检查启动整轮行走训练，但它必须先于把“recovered”写成物理任务标签。

## 4. W63 可执行方法建议

本节是根据项目目标提出的新设计。它不是某一篇论文的复刻，也不意味着以下设计未经实验就具有性能保证。建议让 A–F 围绕同一因果链形成可并行交付的研究增量。

### 4.1 A：等强在线谱基线＋受约束残差＋预测置信

**先冻结问题定义，而不是先选赢家。** 对 NNLS、低秩神经、PANN/混合模型使用相同材料实例划分、world-cell 支持集、历史截断、观测噪声、初始化规则和更新预算；允许模型发挥合理容量，但必须披露参数量、更新时间与缓存。不能让一个模型拿到历史，另一个模型只有当前帧，也不能让一个模型获得真实内部态。

若实际端口允许线性小应变近似，可选固定对数时间网格 τ_j，并将非负广义 Maxwell 基线写成：

\[
\hat\sigma_t=G_\infty\epsilon_t+\sum_j g_jr_{j,t},\quad G_\infty,g_j\ge0,
\]

\[
r_{j,t}=e^{-\Delta t/\tau_j}r_{j,t-1}
 +\frac{\tau_j}{\Delta t}(1-e^{-\Delta t/\tau_j})(\epsilon_t-\epsilon_{t-1}).
\]

后式是分段线性应变下的因果卷积递推。用加权 NNLS 与预注册正则化拟合谱系数，病态区间保留不确定性或合并不可辨模式。若没有直接应变观测，必须先定义可用的运动学代理及误差；若用接触力作为目标，需加入真实面积/几何/边界端口映射，不能把力 N 直接当作材料应力而忽略接触面积变化。复杂接触下它可以是“受约束端口预测器”，不必冒称已识别完整三维材料。

材料身份参数 (c) 与历史状态 (z_c) 分开：参数在一个 rollout/batch 内冻结；状态按实际 world-cell 的读写、卸载间隔与接触事件演化。未知初态应由同等因果观察器处理，不能用真初态喂给某一个对照。参数更新导致储能改变时，需要说明状态重映射/能量账本，不能因为每个固定参数模型均耗散，就声称参数任意在线变化仍自动被动。

神经残差有两条可比较实现：一条学习受限端口力残差；另一条修正自由能/耗散势或正参数化谱，并保持所宣称的结构性质。前者可以更灵活，但不得继承后者的热力学保证。置信度应针对**预测量与预测时距**校准，分接触切换、持续承载、卸载、重访、材料外推等层报告覆盖率与区间宽度。非负性、模型集成分歧和训练损失都不等于校准置信。

**最小预测协议必须含四种目标：**

1. 当前可见输入下的重构，只作诊断。
2. 只使用时刻 (t) 及以前信息的 (t+h) 预测，包含已有执行命令队列。
3. 给定真实未来应变/运动的条件预测，明确标成不可部署诊断，用于分离本构误差与运动预测误差。
4. 控制候选下的反事实预测，未来输入来自候选动作和模型，禁止偷用实际未来运动。

每项至少带 hold-last、常速度/局部趋势、固定标称材料和最强可用 NNLS。时距覆盖 1–2 tick 与原计划的短视界，而不只挑一个 8 ms 指标。分接触事件计算误差，另报告全样本误差，避免大量易预测零力段掩盖失效。先验证 causality，再讨论模型容量；最新重构神经优于 NNLS 的结果仍应保留。

### 4.2 B：前足真实足印＋等待/步频，必须形成可选择的物理机会

把任务设计为一条连贯事件链：前足在实际可达位置承载并写入历史；脚离开后材料继续演化；后续足在“踩旧足印、踩邻近未受载区域、短等、长等或改变步频”中选择。可以设置必要的初始任务环境，但不能在得知后足位置后回填历史，也不能由脚本强制重访后称为策略主动利用。

每次候选应经过同一可达检查与执行映射，保留真正不同的接触模式，不把互斥足印坐标简单取平均。等待计入任务时间与稳定性成本，步频调整保持同样的速度/进度目标和执行约束。对照至少包括固定等待、固定步频、无记忆但有相同动作权限、拥有历史但不做任务导向选择。由此区分“拿到了信息”“制造了可用机会”“真正利用了机会”。

world-cell 记录使用实际接触足印、法向载荷和时间，不只保存计划落点。重访指标建议同时保留：几何重叠面积、归一化足印重叠、重叠区域承载冲量、卸载时长、历史读取覆盖与位置误差。判定阈值由网格分辨率、足印尺寸和定位误差预注册；报告阈值敏感性，不能把任意正面积当作充分跨足因果接触。

共享记忆/足私有/记忆清空/历史时间或位置打乱等**信息干预**，应保持物理材料状态一致；另设“物理状态重置”时必须单独命名，不能混为同一个消融。这样才能判断收益来自可用信息，还是无意改变了地面本身。

### 4.3 C：记忆进入规划之后，还要测它是否具有执行权限

把每个材料候选输出映射到同一条测量链：预测差异 → 候选排序差异 → MPC 接触/时序差异 → 分配力差异 → WBC 力矩差异 → 真实足印/载荷/运动差异。每层保存版本、时间戳、尺度与变化量。正则系数数值大小不决定闭环权限：单位、Hessian 曲率、其他项和约束活跃集都会改变效应。

可为各候选用少量可信材料模型/状态样本形成风险敏感短视界成本，并把接触模式作为离散假设保留；在线模型选择采用激励门槛和滞回，保持 rollout 内模型版本一致。主动信息项必须指向之后确实会用到的查询；若只是最大化不确定性或强行增加重访计数，可能得到昂贵却无任务价值的动作。

GPU 先支持批模型预测、候选 rollout 和训练时多 QP，并测到明确收益；在线 ADMM 另做端到端资格测量。若采用截断迭代反传，训练的是实际截断算法，其梯度不能冒称收敛优化问题的精确 IFT 梯度。对关键方向做小扰动验证，分离光滑分支与接触切换；不需要把 PPO 全部替换为一阶可微控制算法。

### 4.4 D：把 1–2 tick 延迟放进状态，软任务与硬限分层

维护已发出而尚未生效的命令队列，记录传感时间、估计时间、规划时间、下发时间与实际生效近似时间。用最后实际执行的命令推进当前估计到预计生效时刻；对候选延迟 0/1/2 tick 或延迟分布做注册对照。接触模式与材料状态也一起推进，不能只给质心位置加一个速度外推。

WBC 的可软部分是跟踪任务，例如质心、躯干和摆足加速度；不可软部分是执行器实际允许的总输入和必须保持的物理约束。总扭矩必须包括前馈、PD/阻抗及驱动层实际映射；不能只约束前馈后再让 PD 超限。未知硬件扭矩—速度/电流/温度包络应留作 W64 的实测接口，不能凭仿真常数宣称已满足真机硬限。

接触允许滑移时不应硬加无滑动等式；但接触模型改变必须保留同一评估合同。将 Farkas 证书、残差未收敛、材料反解失败、时序失配、运动状态越界分别统计。反解失败不自动说明 WBC QP 不可行，求解器返回也不自动说明实际物理执行可行。

### 4.5 E/F：让联合学习回答交互问题，避免把机制罚分学成结果

优先预注册一组具有物理理由的交互，例如 A 的历史状态预测 × C 的时机/载荷选择，或 B 的可达重访 × D 的时延执行。可用冻结/更新两因子 2×2 设计估计交互；单个模块阴性不自动阻止这类有依据的交互。之后比较 independent、sequential、alternating、simultaneous 时，保持相同组件、训练数据/交互预算、初始化分布和最终查询，训练安排是所操纵变量。

对成本 (J)，一个预定义交互量可写为 (J_{10}+J_{01}-J_{11}-J_{00})，但应按配对任务/种子给区间，不能用单个成功率百分点替代。每个真实执行分支更新自己的学习状态；物理克隆、随机数与观察截断形成可审计的配对，禁止分支互相看见未来结果或借用另一分支更好的材料拟合。

F 的报告将原始任务成本、等待代价、能量/滑移/跟踪项、失败项与机制奖励/罚分拆开。连续重叠量、承载冲量和实际运动收益作为主解释；二值“是否出现重访”保留为辅助统计。这样 0.289 mm² 的微小阈值跨越不会被包装成完整联合方法有效，而材料预测—动作—运动的真实增益也不会被二值门槛掩盖。

## 5. 并行与 W64：资源用在可组合的研究产出上

建议同时推进六类产出，而不是等一个完整大实验结束再开下一条：A 的因果辨识/预测，B 的动态任务与 footprint provenance，C 的动作权限/批规划，D 的延迟与约束，E 的执行几何/学习响应，F 的已注册交互。它们共享冻结的接口/场景快照与评估协议；物理进程池数量继续由实际吞吐和内存测量决定，不能因“有六线”就固定六个争抢资源的大训练。

GPU 时延至少分为模型/场景准备、QP assembly、数据搬运、因子分解/迭代、同步、后处理/WBC、下发；分别报告批吞吐和从观测到生效的 p50/p95/p99、超期率、控制量年龄。缓存要注明首次/热启动、结构变化、材料参数更新和退化例。3.8 万 QP 的离线吞吐可以是训练方法的重要进展，但其在线资格必须独立测量。

W64 Go2＋Orin 准备可以与 W63 方法研究并行，先完成时间戳/驱动接口、实际命令队列、固定模型移植、单候选控制基准与热/功耗条件测量。记录准确 Orin SKU、内存、功耗模式、JetPack/驱动及传感方案，区分 CPU/GPU 计算和外部定位依赖。逐步扩大候选和在线模型数；不要根据 40 Hz 小车模型库或桌面 GPU 赛车 QP 先承诺 Go2 全身 500 Hz。

后台仍按任务数量、样本预算、收敛/失败语义自然结束，不添加人为完成时刻。每天单独文件记录：科学问题、实际改动、运行身份与预算、证据路径、结果/负结果、尚未解决原因、下一步触发条件及 GitHub 提交。原有有效 W61/W62 运行继续按其合同解释；W63 新语义的新训练头不能冒名接到旧匹配实验。

## 6. 本轮没有被文献证明的结论

这 11 篇没有证明本项目已经获得稳定、可泛化的黏弹性跨足记忆行走；没有证明 NNLS 必胜或神经残差必胜；没有证明仅有非负谱就能唯一识别材料；没有证明规划中的历史差异必然穿过 WBC；也没有证明离线 GPU 加速可满足在线控制周期。这些正是 W63 可以形成研究贡献的部分。

优先贡献应表述为：**面向真实可达、带执行延迟的接触决策，利用可校准的局部材料历史模型，在物理执行权限内主动选择接触位置与时机，并通过严格信息/物理干预证明闭环收益。** 这能保持长期 A 材料记忆＋B 步态＋C MPC＋D WBC＋E 执行几何 RL＋F 联合研究方向，同时让每条并行工作都产生可组合的证据。

## 7. 明确未计入精读的资料

- **Delay Robust Model Predictive Control For Whole-Body Torque Control of Humanoids**（Humanoids 2024，Subburaman、Stasse，DOI 10.1109/Humanoids58906.2024.10769888）：核到官方元数据与摘要，HAL 正文请求被拒；不声称已读其算法或实验细节。[HAL](https://laas.hal.science/hal-04811937v1)
- **Adaptive Locomotion on Mud through Proprioceptive Sensing of Substrate Properties**（RSS 2025，arXiv 2504.19607）：下载了 PDF，但本轮未精读正文，未用来承担关键结论。[PDF](https://arxiv.org/pdf/2504.19607)
- 非负谱 2024 后续论文下载命中验证页，未用作已读证据。
- 没有把旧 Residual MPC 清单再算作本轮新增方法精读；本轮保留 AugMPC 是因为动作时机、延迟补偿与观测上下文直接对应当前缺口。

## 8. 可供主审直接打开的关键引用入口

| 核查点 | 首选主要来源 |
| --- | --- |
| 自由能/耗散势、辅助 LSTM 训练角色、表 1 与公式 29 | https://arxiv.org/html/2401.14270v1 |
| NNLS 非负性、正则化、谱不可辨识 | https://pmc.ncbi.nlm.nih.gov/articles/PMC10457811/ |
| 任务导向 prefix→query 信息价值及其近似边界 | https://arxiv.org/pdf/2609.19378v1 |
| 按任务误差容忍度停止主动辨识 | https://proceedings.mlr.press/v305/aoyama25a.html |
| 安全区域扩展、真值 Lipschitz、仿真范围 | https://arxiv.org/html/2603.08905v2 |
| 非周期注入、第二节点补偿与策略频率 | https://arxiv.org/html/2603.10878v1 |
| Flow/PF 接触估计、感知条件与异步时延 | https://arxiv.org/pdf/2610.29568v1 |
| GPU 一步模型库与 CPU MPPI、Go2 外部定位 | https://arxiv.org/pdf/2610.10465v1 |
| 光滑 ADMM、精确梯度条件、batch=1 反例 | https://arxiv.org/html/2611.09937v1 |
| 颗粒地形结构模型＋教师学生的可借用边界 | https://arxiv.org/html/2609.10286v1 |
| Orin 40 Hz、60 点窗口、一步误差与自由预测区别 | https://arxiv.org/pdf/2610.03616v1 |


## 附：本地正文索引

完整原始 URL、阅读范围、文件 SHA256 见同目录 `literature_sources.json`。以下均为本次下载/提取；有 HTML 的条目不冒称已存 PDF。

| 编号 | 本地原文 | 本地正文文本 |
| --- | --- | --- |
| P1 | /workspace/scratch/273b98a619d8/audit_w62/papertext/rosenkranz_2401.14270v1.html | /workspace/scratch/273b98a619d8/audit_w62/papertext/rosenkranz_2401.14270v1.txt |
| P2 | 无；通过 PMC 网页正文读取 | 无；本地同名文件为验证页，禁止作为正文 |
| P3 | /workspace/scratch/273b98a619d8/audit_w62/papertext/toia.pdf | /workspace/scratch/273b98a619d8/audit_w62/papertext/toia.txt |
| P4 | /workspace/scratch/273b98a619d8/audit_w62/papertext/poke_strike.pdf | /workspace/scratch/273b98a619d8/audit_w62/papertext/poke_strike.txt |
| P5 | /workspace/scratch/273b98a619d8/audit_w62/papertext/psane.html | /workspace/scratch/273b98a619d8/audit_w62/papertext/psane.txt |
| P6 | /workspace/scratch/273b98a619d8/audit_w62/papertext/augmpc.html | /workspace/scratch/273b98a619d8/audit_w62/papertext/augmpc.txt |
| P7 | /workspace/scratch/273b98a619d8/audit_w62/papertext/contactflow.pdf | /workspace/scratch/273b98a619d8/audit_w62/papertext/contactflow.txt |
| P8 | /workspace/scratch/273b98a619d8/audit_w62/papertext/lla_mppi.pdf | /workspace/scratch/273b98a619d8/audit_w62/papertext/lla_mppi.txt |
| P9 | /workspace/scratch/273b98a619d8/audit_w62/papertext/smoothedturbompc.html | /workspace/scratch/273b98a619d8/audit_w62/papertext/smoothedturbompc.txt |
| P10 | /workspace/scratch/273b98a619d8/audit_w62/papertext/gm_loco.html | /workspace/scratch/273b98a619d8/audit_w62/papertext/gm_loco.txt |
| P11 | /workspace/scratch/273b98a619d8/audit_w62/papertext/lla_embedded.pdf | /workspace/scratch/273b98a619d8/audit_w62/papertext/lla_embedded.txt |
