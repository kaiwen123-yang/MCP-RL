# W61 源码与闭环证据审计（供总审查整合）

审计时仓库：`repository root`，HEAD `1fd85c6c64dcbca81076733ed79718b03ccd4fa5`。本文件为临时分析，不修改仓库，不执行训练、仿真、提交或推送。2026-11-30。

## 1. 先给判断

已有可信的稳定基线，但它的身份是原 contact-event schedule + centroidal force QP MPC + articulated inverse-dynamics WBC + frozen W44 cap actor，并不能概括成“新 PANN/WM、GPU MPC、混合 E 策略和全模块联合已经稳定”。W61 的研究六线已有相当多真代码、真更新、真机器人物理闭环，不是空框架；主要问题是模块证据和最后目标之间还有明显断层，以及公共下层失败仍在污染许多上层比较。

最应整组处理的是：

1. **将已证明有用的数值求解方式与材料可达力域纳入同一公共新版本**。等式消元已经在一个 B3 A/orbit 身份跑通 E60；E 长回合仍用旧求解器。材料反解又在 WBC QP 之前接受无约束载荷目标，MPC/WBC 没有同一材料域上界。
2. **用可达的接触/足印任务把材料记忆、步态和学习权限连接起来**。旧 W59 288 个目标中，168 个没有 FR source，61 个没有合格 RR pair，15 个 pair 无足印交集；这不是只调优化器就能解决的问题。W61 增加了轨道/hold/几毫米脚端扰动，但尚未证明覆盖原 12-target 链。
3. **在同一可运行下层与真实执行模型上做 A+C、B+D、E 的小矩阵，而非把更多预算直接加到不一致的接口上**。C 的刚体短任务多数跟踪比固定 QP 差，M1 history 8/8 在第一次规划动作之前中断；F 真联合但仅 0.36 s support + 0.76 s query，不能替代长程集成。

## 2. 已有数值修复不能再当未做

### 2.1 两个旧故障和一个新闭环

源码：`scripts/w61_equality_wbc.py:8-51`。在不改变原目标/硬约束的前提下，以 SVD 构造等式解的仿射空间，消去等式、按不等式法向缩放，再用原预算 OSQP 求解，映回原坐标验证原行残差。

原件：

- `results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/wbc/d0-5901-0023/result.json`：W59 36.774 s 的原 QP 在 4000 迭代中断，但 LP 可行；等式消元在同上限下 1725 迭代解出。
- `.../wbc/d0-bd-a-14p900/result.json`：W61 B3 A/orbit-fixed 的 14.900 s QP 也 LP 可行，等式消元 1350 迭代解出。
- `.../gait/bd-reduced-v1/w61-bd-reduced-v1-a-orbit-reduced/result.json`：已经不是只做矩阵诊断。完整 60 s，`stage_passed`，合法材料往返 1 次，0 侧向退出。原 orbit-fixed 在 14.9 s 中断。新运行 source runtime 中有 `equality_solver=48c72d6...`。

这个新闭环只有一个名义 A 身份。其速度 ISE 0.1618145、绝对机械功 781.9818 J，目标计数 source=2/12、pair=0/12、match=0/12；它证明数值修复能挽救一个任务执行，不证明机制完成，也不证明所有 E/QP 故障解决。

### 2.2 修复没有普遍进入 E

`rg EqualityReducedWBC` 只发现 `scripts/w61_b3_components.py:23-25` 的 `role=reduced` 接入，以及相应 prepare/pair 脚本。`scripts/w61/learning/collect.py:19` 导入 `orbits.FController`；`scripts/w61/learning/orbits.py:9,73` 继承原 `s1_w59_f_backend.FController`，没有该 mixin。不能把 B 的一次新闭环归给 E 13 个技术中断。

原 `_solve` 在 `scripts/s1_w54_f_r52_backend.py:440-461` 每次创建 OSQP；`warm_starting=True` 只开启能力，没有跨 tick 保存状态。仅显式传入 warm 才初始化 x。WBC 调用约 707 行没有 warm；因而“已经开启 warm start”不等于实际在用跨步 warm start。新版本若持久 solver/映射 warm start，需要在接触集合改变时按原坐标/对偶行身份转换，不能直接复用维数碰巧相等的向量。

### 2.3 本审查对新 E 失败的额外只读证据

root 从远端 ZIP 取出的原件中，本地可得 7 份完整 failed-WBC P/A/q/l/u；另一个 E-Fisher6003 B short U1 只有 solver-failure，未取到矩阵。

我只使用现有 SciPy 1.17.0 的 HiGHS 检查原硬约束线性可行性，无训练、无仿真，也未修改依赖。**7/7 均可行**，可行见证原行最大残差约 `1.63e-13` 至 `2.16e-12`。原 OSQP 都在 4000 次到限。6 份失败时 force bounds 表示四脚 active；SPO6003 B short U2 为三脚 active。

详见 `e_failed_qp_feasibility.json`，含每份矩阵 SHA256、原迭代/残差、可行证据。本环境无 OSQP，因此没有声称这 7 份在等式消元后均会同预算收敛。SPO 的低姿态案例也 LP 可行，说明线性 QP 可行并不保证非线性真实闭环安全。

## 3. 材料反解与 MPC/WBC 的确证接口缺口

### 3.1 上层力分配没有同一材料域约束

`scripts/s1_w54_f_r52_backend.py`：

- `_redistribute` 约 531-541 行按 required wrench 做加权无约束 `np.linalg.lstsq`，没有材料可达法向上界。
- `wbc` 约 573 行先取得 force_target；633-635 行在 QP 构造/求解之前调用 `soft_reference(...max(0.,force_target[leg,2]))`，把目标力反解为脚端位置参考。
- 691-696 行的 WBC force identity 对 active 脚只有法向非负/预载下界，未放同一材料 forward law 的可达上界。
- `scripts/w61/learning/orbits.py:155-157` 的 MPC 输入明确 `force_normal_upper=np.full((n,4),np.inf)`；`s1_w55_f_r55_backend.py` endpoint plan 也如此。

因而材料域错误会在求解器有机会重新分配载荷之前抛出。即使把等式消元推广到 E，也不会自然解决这些反解错误。

### 3.2 原反解和加速反解共有的 bracket 缺口

原版 `src/tm02/s1_material_prediction.py:23-58`；加速版 `scripts/w61/execution_speed/physics.py:105-149`。

它们均从同一发布的 ground clone、最低脚底排序的 ownership/面积、自由恢复状态构造下端；以 `h * .02` 为上端，只检查 `F(upper)-load < 0`，然后直接 brentq。没有显式记录或核验两端有限性、区间顺序、下端符号、接触边界的残差容忍。

root 已从正式原件核出 4 个 `requested_load_exceeds_material_domain` 和 1 个 `f(a) and f(b) must have different signs`。进一步取得 `normal-execution-error.json` 后，信息比只看异常名称强得多：

| run（均为 final v032） | target N | measured N | 首个错误 |
|---|---:|---:|---|
| E-Fisher6003 A recovered U1 | 109247.7503 | 64.4611 | 请求力超域 |
| E-score6002 B short U2 | 1321.5771 | 69.4715 | 请求力超域 |
| E-score6003 A recovered U1 | 25749078.5041 | 76.7946 | 请求力超域 |
| SPO6003 B recovered U1 | 4835.2185 | 68.3749 | 请求力超域 |
| E-score6003 B short U1 | 5.9433743e-30 | 2.53669 | brent bracket同号 |

原记录 `inverse_error_details.json`。四个超域 detail 的 requested_force_N 均等于 target，**已确定失败发生在 target 反解**。量级不是“材料稍微太软”：实际测力约64-77 N时，上层已请求约1.3 kN、4.8 kN、109 kN甚至25.7 MN，必须追溯 required_wrench、MPC state/acceleration feedforward 与无约束lstsq分配链。需要保存 `G*scale` 的 singular values/rank/condition、active contacts/transfer weights、required wrench、原MPC力和分配力。病态分配或动态参考爆炸是优先假设，现有error文件尚不能在两者之间定因。

brent例 target 约6e-30 N，明显接近零载荷，而源码仅 `load==0` 才走free-contact边界。这与“极小正请求触发下端数值残差”高度一致；仍应保存/replay该时刻ground e/q和两端残差才能确证。合理处理是基于前向力残差容忍与单边接触精度的零载荷/端点处理，而非任意调宽strain域或隐藏异常。

以上源码防护缺口确定存在。所有两端有限性、区间顺序、下端符号、接触边界残差都应有原件；不能仅凭异常名称断言上端超限导致brent同号。

一般诊断仍要区分两步：`normal_reference` 先反解 target，再反解 measured；本次4例已核为前者。若将来 measured 在观测模型看来不可达，问题是 observer/离散时钟/面积一致性，裁剪 target 并无帮助。

建议新版本的实质修复：同一因果发布状态/面积/ownership/控制 dt 前向计算可达法向力域，交给 MPC、力重分配与 WBC 共同使用；将材料参考从无约束外部反解变成在可行力域内的一致变量/局部约束。对于真正不可达的任务，要保留不可达结果，不伪造力或放松原 strain 域。单纯 try/except、强行 clipping、增大迭代数都不足以回答问题。

## 4. A：材料族与世界模型真实实现

### A1 材料族

`src/tm02/w61_material.py` 实现小应变各向同性、非负系数的体积/偏应变能量基与多个固定 tau 的松弛支路。`MaterialResponse.step` 对内部状态做 BE 更新；`Family` 从 support 特征编码至低维 latent，并生成正系数；低秩响应 GN、自适应/各向同性 GN、ANIL、embedding 和 GRU 等对照有真实实现。`src/tm02/w61_material_columns.py` 用 traction-free lateral boundary 和世界列、公共脚底位移/精确面积求反应及卸载恢复。

这不是“旧 PANN 加个标签”，但也不等于完整原非线性材料律已经拟合成功。最初 family 数据是独立 synthetic coupon histories，support 内包含多轴应变/应力全历史；实际 foot 接口可见的信息不同。后来的 forefoot 是必要的部署信息桥接。不能从 coupon loss 直接推断原 M1 长轨迹适配有效。

### A2 世界模型

`scripts/w61/material/discrete.py` 将 q/v、PD held action、力和接触约束放入半隐式离散结构；MuJoCo rigid matrices 和 FK 查询使用 detach→CPU→numpy，故不构成完全可微配置链。新 `response_model.py` 将残差放在 held command/mean force/end force/actuator 四组 12 维物理端口，经法向 softplus、切向投影和有界执行求解再积分。

这是比直接 whole-state residual 更有针对性的结构；最终判断必须看新匹配 held/control counterfactual 指标和真实动作方向，不能用训练误差作为规划准入。root 的实验审计负责 A/A2 结果全表。

下一步重点应由误差来源分组：执行器 holding 与控制离散、触地模式/几何的状态跳变、材料 hidden state、参考/实际 WBC 接口。若没有对当前实际执行 map 的短时可信性，先作局部预测/候选排名，不直接引入长程 pathwise reward 梯度。

## 5. B：轨道与足印机制

### 实现边界

- `scripts/w61_controlled_orbits.py`：trot diagonals 与 crawl 单脚 chart；计划段 4-7 切 crawl，其余 trot，.20/.166 s 时长加 crossing feedback。脚目标由名义脚位、速度、姿态反馈决定；material-conditioned 条件来自简化 indentation/load EMA 与世界位置衰减，不是新 A 的条件 PANN。
- `scripts/w61_support_bridge.py`：使用 capture point 在剩余支撑三角形的重心权重控制 COM bridge；transition 不可接受时 `lock_diagonal=True`，以后回到 trot。完整成功轨迹可能依赖拒绝 crawl。必须同时报告实际 chart、bridge rejection、source/pair 计数，不能只报告模型名叫 orbit。
- `scripts/w61_orbit_decoder.py`：随机特征 ridge + 4 次 Huber IRLS，用完整训练路线的真实落脚/速度等拟合；运行时将输出与启发式参考混合并 clip。是已测响应解码，不是已求解的周期轨道动力学最优解。return-map ridge 谱半径只是采样邻域描述，不能作为鲁棒轨道稳定性证明。

### 真结果

`.../gait/rigid-orbits-v1/result.json` 12 条中仅 2 条完成；原 library/cpg/feedback/material/orbit 多在 2.6-3 s 左右失败，bridge 两个 query 存活。

原 M1 E60 B×D（`.../gait/bd-m1-e60-v1/*/result.json`）6 条 5 完成，唯一 A orbit-fixed 数值失败已有 reduced 单独补试通过。与 W59 B0D0 对比在 `.../gait/bd-interactions-v1/{a,b}.json`：

| 条件 | A ISE | B ISE | A abs work J | B abs work J |
|---|---:|---:|---:|---:|
| 固定步态 + 固定 WBC | 0.056234 | 0.060611 | 709.992 | 714.278 |
| 固定步态 + hybrid WBC | 0.037498 | 0.040399 | 705.062 | 707.510 |
| orbit + 固定 WBC | 14.9 s 中断，不能比较完整值 | 0.159611 | 不同曝光 | 782.341 |
| orbit + hybrid WBC | 0.091794 | 0.165661 | 792.153 | 790.281 |

因此 D 在固定步态上的跟踪改善约三分之一是一个值得继续的真信号；B 加入后不是整体改善。因 A orbit-fixed 暴露不足，B×D 交互必须使用已有 common-prefix 或另列完整版本，不能拿不等长机械功比较。

`.../gait/m1-first-traverse-v1` 14 条里固定 A/B 均到达，library A/B 和 CPG A 物理失败、CPG B/decoder6112 A 技术中断；其他可行臂完整 16 s。固定 A/B ISE .029426/.030470，而 orbit .071375/.078682，学习 decoder 约 .0806-.1657。`m1-matched-style-v1` 6 条里 5 完整16 s，style6111 B 在4.918 s跌倒。新的 style 学习没有建立匹配强基线优势。

原 12-target 机制完全达标仍未出现。B3 E60 reduced A 只有2个source、0pair、0match；16 s 某些 decoder 可有2个match，但不是12/12。不能把更高 source 片段数当成论文机制目标达成。

### 旧机制缺口已归因

`.../gait/legacy-coverage/result.json`：288 targets = 168 no_source + 61 no_pair + 15 pair_no_match + 44 passed。no_pair 的来源事件中，172 次 FR 自己先重载，33 次 RR 在 traversal 之后，8 次无后续承载；15 pair_no_match 均零 footprint intersection。

下一步需**先写出在现有动作权限下可达到的世界足印/延时集合**，把 FR source→release→RR reload 的机会当作实际动作任务。可设计受限脚印/时序控制，保留同基线速度和任务推进约束，再比较 full/private/reset memory。新增目标独立登记；不改变旧 world key、foot order、gap 或计分规则。不能一边更改 gait 一边继续把旧空间目标默认视为必然可达。

## 6. C：GPU 确有接入，但规划模型/执行接口仍弱

### 真实代码

`scripts/w61/mpc/problem.py`：14×25 ms=.35 s 的 SRB transfer predictor，16维（2×8）连续变量，离线4模式；刚体/KV场景，不是原非线性 TM02 的全状态。模型持有每脚旧/新足印世界格 overlap，但明确假设四脚 footprint 彼此不交；J/h/I 在 origin 冻结，用 `tau=bias-J^T f` 近似限制力，未包含未来 articulated qdd、PD hold/脚端运动实际分配。

`solver.py` JAX jit+vmap 确实跑 GPU 候选预测；numpy proposal/refinement 会同步和往返数据。`controller.py:33-57` 只在全确认 stance 决策，实际仅执行两种 simultaneous diagonal（staggered只离线）；求出的 force preference 再经原 force QP 投影（59-77 行）和 WBC 执行。它没有取代完整 CPU 机器人/WBC。

旧 `finite_proposal` 最终回传 best sample/refined，不应与标准 weighted-mean MPPI 混称。但 `weighted.py` 的 mppi_mean/quadratic_mppi v2 已实装并完成匹配对照，不能在新计划里把它写成尚未补的算法。

### 刚体实际闭环多不如固定 QP

`.../mpc/w61-c-transfer-closed-v1` 和新 `w61-c-mppi-candidates-v2`：

| 方法 | query0 ISE | query1 ISE | query0 abs work J | query1 abs work J |
|---|---:|---:|---:|---:|
| 固定 QP | .003928 | .004504 | 72.245 | 68.745 |
| hybrid v1 | .048828 | .074224 | 106.506 | 108.493 |
| local v1 | .036886 | .039822 | 95.568 | 86.391 |
| mppi v1 | .071256 | .036734 | 106.149 | 86.580 |
| vr_mppi v1 | .097803 | .030122 | 112.030 | 86.069 |
| weighted mean v2 | .032307 | .008350 | 85.350 | 71.647 |
| quadratic MPPI v2 | .086546 | .026266 | 112.363 | 86.457 |

这些是已完成4.8 s案例，不能用“走得更远”掩盖超过目标速度导致的 ISE。v1 dev0 VR-MPPI 还在4.188 s WBC primal infeasible。

### 时间预算内算法可能没有被真正区分

`timed.py:44-57` 给 QP/WBC 留50 ms，总80 ms，首round必跑，下一round需残余预算。新 wall-v2 每次决策实际只一个 sampling round。`weighted.py:32-47` 的 quadratic covariance/mean 修正只影响后续 round；没有后续round时两个方法返回相同物理 weighted mean。实际两个 query 上 mppi_mean 与 quadratic_mppi 的轨迹摘要逐指标完全相同，不能当作两种算法相互验证。

这里的80 ms是单次控制计算预算，和用户禁止的“任意后台截止时间”不同，应保留部署可行性量测。基线/新法全链 feedback_overdue_fraction 都为1，2 ms反馈频率是仿真采样率，不是已证明的500 Hz实时控制。wall-v2决策仍有1-2次80 ms超期，p95有约95-100 ms。

### M1 history 对照未发生处理效应

`.../mpc/w61-c-material-history-v1` entry/retrace×virgin/private/shared/posterior = 8 条，全部在0.662 s 同样 `wbc: primal infeasible inaccurate`，所有 `history_decisions=[]`。代码 `history.py` 的观察/候选构造是真实存在，但这批实验没有到达第一条 memory-conditioned plan。不能据此判定四种memory没有差异，更不能宣布C+M1成功。

`history.py` posterior 是3个k场景和因果force-depth mismatch概率，非对完整原材料律后验；观测 memory 转为初始压陷，再进入KV predictor。需在明确模型简化和实际decision暴露的条件下解释。

下一轮应在可运行统一底座上，记录 `predicted action → force QP projection → WBC force/torque → actual plant` 的逐段误差/约束active set，再选择改模型或提议。GPU batched forward可有用，但不能靠增加候选数补掉执行 map 错配。

## 7. D：任务几何与内模有局部价值，鲁棒性未建立

`scripts/w61_natural_wbc.py` 用 loaded+confirmed+observed contact 形成局部 chart；刚体3方向，软法向排除只保留切向2方向；SVD/任务惯量/可达投影修改体任务目标，并增加 `Jc qdd=-Jdotv` 约束。`coupled/decoupled/hierarchy` 实现不同；hierarchy先求主任务再锁 achieved task ±1e-6，再求其余任务。新 chart 在18 ms smoothstep 内转入修正。

`w61_wbc_internal_model.py` 拟合两个谐波的rank2广义加速度残差；在线 ESO bias + phase amplitude，用同接触模式的创新量更新。它只修正 WBC objective，没有往 plant 注入助力。

`.../wbc/rigid-all-v1/result.json` 16 条13完成，hierarchy 3条失败；`.../wbc/perturbations-v1/result.json` 16条8完成：load/friction的4种方法均完成，delay-bias/combined全部失败或数值中断。

load案例 ISE：fixed .0293379，ESO .0172859，decoupled .0273688，hybrid .0172165。大多数改善已被普通 ESO 解释；不要把全部改善归到自然几何/周期内模。friction：fixed .0042411，decoupled .0041497，ESO .0047869，hybrid .0048727，复杂方法反而更差。

新 B3 固定步态hybrid A/B E60的约33%跟踪改善是真信号，值得独立重复与matched ESO/phase ablation；但没有delayed/combined扰动稳健性证据。检查接触chart是否把实际滑移脚当硬no-slip、接触rank跳变/过渡、内模估计与新步态相位是否匹配，属于有依据待验证机制，不能先写成确证根因。

## 8. E：真实混合学习与 E-score，但权限/几何有限

`experiments/terrain_memory/w61/learning/hybrid.json` 与 `hybrid.py`：输入是真因果 controller_state + previous mode/elapsed/eligibility，固定asinh，64×64 tanh actor/critic。模式是名义 diagonal transfer 或 four-foot hold，hold不能紧接hold；transfer连续权限仅前后±8 mm、横向±4 mm、apex±4 mm、release 50-90 ms。不是能任意选foot order/路径/地面cell的策略。

`collect.py` 使用独立真物理轨迹与hashed RNG域，事件时间计数；Gaussian/Categorical mixed likelihood 与mask完整；连续时间discount、GAE和terminal/truncation有区分。此前低32位seed碰撞已修，不能重复列为当前未修bug。

`update.py` 确有PPO、SPO和Fisher+response geometry的CG/backtracking自然梯度；E-Fisher消融已在正式矩阵内。v1 E几何约束松弛导致等于Fisher后，v2加入基础geometry权重且在formal数据0时登记，不能笼统指控事后调结果。

关键边界：`orbits.py:44-70` 写得很明确，geometry响应包括release时间、两时点名义承载分配和三相位C2脚端扰动，**不含 post-QP actuator**。不是世界模型pathwise训练，也不是实际WBC/plant响应Jacobian；imagined transitions=0。有真实新优化器，不等于其几何准确刻画真正执行。

奖励沿用progress/time/indent/slip/cap/lap/physicalfailure，不直接奖励FR→RR机制覆盖。动作权限是否足以实现所有固定world-key目标尚未验证。

另一个新协议应解决的边界：`collect.py:70-83` 在 technical 时丢弃当前未闭合pending event，不给物理failure penalty。纯数值错误这样隔离有理由；但若材料参考不可达是policy可控动作诱发，全部视technical cut会改变可辨认的优化目标。现证据未证明策略利用了该缺口。下一轮应区分数值到限、材料参考不相容、真实材料/物理失败，并明确可控可达性代价，不回填旧reward或旧身份。

## 9. F：真联合，但不是全系统联合证明

`scripts/w61/joint/heads.py` / `train.py` / `plant.py`：NA=6、NC=6；A为3维初始材料code+rank1预条件器，C为2×3条件proposal头。A骨干固定，support上K=2 FD-GN适配，最后1/3support作校准。C是真正影响有限预算候选/实际footshift、height、ramp的头。四种独立/顺序/交替/同时更新用配对真实正负query，4轮×3seed×4method，有实际黑箱联合学习。

但A到C主要只传一个effective stiffness scalar（heads.py35-39）；原完整历史材料预测没有作为所有未来闭环state进去。C残差模型（91-112行）是手工速度/pitch/compression近似，2个handover modes、dx±14mm、height±2mm。不是A条件世界模型驱动完整全身MPC。

物理任务0.36 s support+.76 s query；`completed`只表示query_steps完成3800个5kHz步。原件“12/12头完成”代表评测完成，不是全部query成功。root/实验agent核24个unseen中每臂3成功3失败，应明确约一半短query发生问题。

我另核了lateral push是否跨micro累加：`plant.py:124`先调用 `JointMaterial.before_physics`，后者 `scripts/s1_go2_joint_material.py:74` 每次清空 qfrc/xfrc，因此该累加疑点已排除，不应列为bug。

## 10. 建议的成组下一轮（给总计划整合，不在此启动）

### 公共新底座：优先完成，其他线的开发可并行

1. 全部已有新E failed QP按原件hash形成诊断集合，先在原服务器相同OSQP版本/预算测等式消元、行尺度、正确warm start；结合真实姿态/扭矩/接触把“线性可行、动态可恢复、真实安全”分开。此前36.774/14.9矩阵无需再次当新发现。
2. 建立forward material admissible-force API，统一footprint/ownership、时钟、strain域；同时改MPC force caps、重分配、WBC与soft-reference。先诊断4例巨量target从MPC参考还是lstsq病态而来，不能单归咎材料。必须报告是否 target 或 measured 反解失配，保存两端与e/q；极小正请求按可验证前向残差精度处理接触端点。
3. 在独立新版本回归固定A/B E30→E60和代表性长回合、材料入口/回转/重载/扰动。原W59与已封存W61结果保持冻结，不能把旧未结束头换后端接续后仍称同一算法结果。

### 同时可以运行的研究包

| 包 | 主要问题 | 必须保留的对照与产物 |
|---|---|---|
| A / response | 材料观测与实际执行模型误差在哪里 | simple KV/NNLS/old PANN/conditional family；held command与真短query方向；force-domain校准 |
| B / footprint | 合法FR→RR机会是否可达并可控 | 固定gait、bridge、decoder；目标机会集合、真实足印面积、first-arrival/release/gap；不只画步态 |
| C / execution | GPU候选是否在真实投影链后有收益 | 固定QP、matched weighted MPPI、局部/混合；至少两轮才比较quadratic proposal；统计QP投影扭曲与真实decision暴露 |
| D / robust WBC | 改善来自ESO、几何还是phase | 原WBC/消元-only/ESO/geometry/combined；负载、摩擦、延迟、接触转换；common-clock能耗 |
| E / learning | 优化器、执行几何、动作权限各自的作用 | 固定下层的PPO/SPO/E-Fisher/E-score；相同真实used预算；zero-policy/学习曲线；先证明动作范围可达任务 |
| F / interaction | 哪对组件真正互补 | A×C/B×D matching2×2，冻结单模块身份；独立/交替/联合相同曝光；先提高短query存活再扩长 |

这些是六研发包，物理进程数由已有共享pool和实际资源决定。不要六包各自私建六槽，双collector仍原子2槽。GPU可优先批量A/WM训练与C并行预测，CPU上原MuJoCo/OSQP无法靠占满96G显存自动提速。后台仍 `deadline=null`，执行阶段的有限样本/有限更新/故障终止保留；控制时间预算不是后台任意截止。

## 11. 审读覆盖与未覆盖边界

完整阅读主要治理/协议：`AGENTS.md`；W61机器合同；`docs/S1_W61_RESEARCH_PLAN.md`（前半前轮阅读、后半本轮补读）；hybrid/response-update/joint forefoot/C wall contracts及材料family index。`docs/S1_DAILY_WORKLOG.md`只读/检索相关尾段，没有把重复的整份逐字计为源码证据。

完整或连续主要算法阅读：

- A：`src/tm02/w61_material.py`、`w61_material_columns.py`；`scripts/w61/material/discrete.py`、`response_model.py`、`train_response.py`。
- B：`w61_controlled_orbits.py`、`w61_orbit_decoder.py`、`w61_support_bridge.py`、`w61_b3_components.py`、`w61_b3_pair.py`、`w61/prepare_b3_pair.sh`、`w61/gait_target_ledger.py`、`w61/bd_factorial.py`。
- C：`scripts/w61/mpc/{problem,solver,proposal,weighted,controller,history,timed}.py`。
- D：`w61_natural_wbc.py`、`w61_wbc_internal_model.py`、`w61_equality_wbc.py`、`w61/wbc_failure_qp.py`。
- E：`scripts/w61/learning/{hybrid,orbits,update,collect,campaign}.py`。
- F：`scripts/w61/joint/{heads,train,plant}.py`。
- 关键依赖：`s1_w59_model_fields.py`、`s1_w59_f_backend.py`、`s1_w56_f_r58_backend.py`、`s1_w56_f_r60_backend.py`、`s1_w55_f_r55_backend.py`、`src/tm02/s1_material_prediction.py`、`scripts/w61/execution_speed/physics.py`；原r52 force-MPC/solver/WBC主块，`s1_go2_joint_material.py` attach/before/after physics，`s1_go2_r11_policy.py` control/before/finish，`s1_w59_planning.py` controller_state与`learning.py` original_reward。

结果：W61总index，两个旧failure诊断、rigid/perturbation WBC全scalar结果，B rigid/decoder/style/legacy与B3 E60/reduced/16s完整结果摘要，C全部 transfer/candidates/wall/history摘要，B×D交互全测量；root取得的7个原始失败矩阵与13中断分类。较大的provenance或每帧raw不是全部人工逐字阅读；本agent未看视频（root负责）、未全读A/A2/F全部统计（实验agent负责），未检查仓库每个历史分支或binary每字节语义。不能以本报告声称整仓无遗漏。

## 12. 可直接用于最终判断的措辞

“目前已经从‘能不能走’推进到了‘稳定基线可复用，多种新模块已跑过真实闭环，但模块收益与完整材料记忆目标尚未贯通’。接下来能继续实验，而且应成组并行；优先共同修正材料参考、力分配和WBC求解的一致性，并把足印机会和动作权限连接起来。单纯把现有弱闭环的训练预算放大，或者同时堆更多模块，不会自动解决这些已定位的接口问题。”
