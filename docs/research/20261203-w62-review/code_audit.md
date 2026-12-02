# W62 → W63：X / D / C / GPU projection 源码与实证审计

审计冻结源：`0d796efd9564fd4a23cf747a69b543e09e376116`。本稿供综合复核和下一轮计划使用；没有启动物理、训练、策略更新或修改控制源码。计算仅限已保存矩阵/证书的哈希、线性代数乘法，以及已保存日志的统计。现行身份、阶段状态以 `results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/index.json` 及各 lane 最终结果为准，不能用 AGENTS 顶部较早的“正在执行”快照替代。

本稿相对路径都以仓库根目录为基准。附属复算位于本稿同目录；`raw/` 保留本次从已发布 Release ZIP 按成员读取的7组失败矩阵；其余成员读取记录见 `original_retrievals.json`，不重复保存全部视频/大日志。读取过程中校验 ZIP CRC，小矩阵另外逐一对照发布的 SHA-256。没有重新计算整个大 ZIP 的哈希，不冒充下载了全部原件。

## 1. 结论与必须修正的表述

1. **W62 已经完成了共同底座的实质性修复。** 原力域上界已进入 MPC、受约束载荷分配、WBC 与 target/measured 两次材料反解；WBC 已在原硬约束上做等式消元。C0 与 reduced 的 A/B 长回合已正式通过。下轮不能把这些已经完成的接口工作又写成从零建设。
2. **D 的失败需要分四类。** E30 的 21 个失败实际是 2 个“原 QP 可行但数值求解失败”、5 个“原 QP 有硬不可行证书”、5 个 `body_fall`、9 个 `invalid_contact`。全部 10 个 combined 都尚未进入软材料区，实际为 4 次跌倒、6 次非法接触，不能统称材料失效。给软任务增加 slack 不能让一个已经固有硬不可行的状态变可行。
3. **当前 delay-bias 是 1 个 2 ms 控制 tick 的执行命令延迟，不是观测延迟。** 预测器首先要对齐已提交命令的队列、应用时刻、固定偏置和实际 actuator hold；不能凭“延迟”这个词给观测器加一个不对应实现的预测。2 tick 是新扰动身份，当前代码只实现了 `==1`。
4. **C 有真实权限，不能由 `1e-4` 一个数字断言其虚设。** 离散 hold/guide 模式直接改变执行；力偏好进入 MPC 二次目标，原力正则是 `1e-5`，力差分是 `1e-4`。已有 20/100/350 ms 的实际响应变化。真正风险是 C 的 SRB/KV/静态力矩代理和实际 articulated WBC、命令 hold、接触几何之间不一致；当前对照并未显示 hybrid 胜过 CPU QP。
5. **GPU projection 证明了某类离线批量运算很快、原约束可行性可复核，不等于在线候选价值准确，也不等于 500 Hz 全链路实时。** 43–48 倍比较来自 2 个冻结状态下 19,082 个 program 的 CPU/GPU 同算子对照；CPU 组装与分解不在这段时间内。成对闭环价值方向的粗复核只有 41/74 一致，且该比较也不隔离后续动作的影响。
6. **真实力矩、关节范围、非活动脚零力、单边接触与材料应变域保持硬边界。** 可松弛的是任务参考、参考变化、非必需预加载偏好、与识别误差有明确边界的模型兼容量。原实现的十子步力矩/关节预测本来就是冻结 M/h/J 的局部近似，不能把它包装成非线性真实安全证明。

## 2. 执行路线、继承关系与时间尺度

### 2.1 Route F 是现行生产路线；Route N 代码没有全部删除

`scripts/w62/qualify.py:66–69` 为当前 X/D 配置写 Route F。E 最终 runner 明确选择自己的 F backend（`scripts/w62/learning/final.py:90–97`）。`scripts/s1_go2_r11_runtime.py:172,221,235,473,485–491,593` 仍保留 N/F 分支：可以说当前纠正后的生产身份用 F，不能说仓库已经删掉所有 N 实现，也不能追溯性地把早期错误身份计入 F 的结果。

`scripts/w62_control_backend.py:1–27` 动态组装的常见带 gait、D、C0 类顺序是：

library 分支为 `[AppliedCommand（有命令延迟时）] → FootprintB0 → TaskDynamics → CommonForceControl → ReducedControl → W59 → W57 → r60 → r58 → r55 → r53 → r52 → object`；材料步态分支在 FootprintB0 前还有 `MaterialOrbit → FootprintOrbit`（分别见 `scripts/w62/motion/material_orbit.py:10`、`scripts/w62/motion/orbits.py:12`）。没有该模块时相应 mixin 不入 MRO。对 `scripts/w62/` 与 `scripts/w62*.py` 搜索没有名为 HybridOrbits 的类，不能把概念名称当作当前执行类名。

`CommonForceControl` 本身继承 `ReducedControl`（`scripts/w62_common.py:74`）；所以把 ReducedControl 写在 CommonForceControl 前面是错的。末端是 `s1_w54_f_r52_backend` 的实现，而不是可以任意省略版本的另一份 W54。E 的 `FController(FootprintB0, CommonForceControl, W59)` 位于 `scripts/w62/learning/actions.py:87`，并不自动带 D 的 TaskDynamics。未来组合必须显式记录 factory 的实际 MRO，不能从类名存在推断某模块已在某个实验臂执行。

基础继承定位：`s1_w59_f_backend.py:6,20`；`s1_w57_f_backend.py:8,11`；`s1_w56_f_r60_backend.py:2,5`；`s1_w56_f_r58_backend.py:4,10`；`s1_w55_f_r55_backend.py:9,40`；`s1_w55_f_r53_backend.py:9,18`。

### 2.2 50 / 500 / 5000 Hz 是逻辑时钟

配置 MPC replan 20 ms、WBC 2 ms、plant 0.2 ms；MPC 自身 horizon 为 14 × 25 ms = 350 ms。`scripts/s1_w54_f_r52_backend.py:765–775` 每控制周期更新模型和调度，按 replan 标记更新 MPC 后再 WBC。`scripts/w62/motion/world.py:30–31,154` 同样保留逻辑时钟。

D 的真实端到端 feedback P95 在许多格为约 40–66 ms；示例 base/load/B 为 63.250 ms、base/delay/A 为 42.283 ms。C hybrid A 的 end-to-end P95 为 134.974 ms。它们可以在仿真逻辑上严格按 2 ms推进，却没有证明真实硬件每 2 ms完成。硬件/NX 实时门仍未通过，不得用 GPU kernel 加速倍数替代。

## 3. 已经完成的共同底座与剩余边界

### 3.1 原力域已经贯通，不应再次宣称完全缺接口

`scripts/w62_material_force.py:16–73` 从当前因果发布状态复制材料状态，以自由零载 step 得下端，以各主应变不超过原 `.02` 的边界得到上端，forward 求最大可承受法向力；target 与 measured 分别在同一 FootForce 关系下反解，端点有量纲一致容差，超域显式报错。`published_feet:76–86` 使用共同最低 sole ownership；非软足返回无穷上界。

`scripts/w62_common.py` 的闭环链已经是：

| 环节 | 实际实现 | 尚未证明的部分 |
|---|---|---|
| 当前发布 | `update:75–85` 检查 observer.time=t，构造当前 2 ms 足端力域 | 当前 nominal belief 与 unseen 材料真值一致 |
| MPC | `horizon_force_limits:93–104`、`replan:106–137` 将有限法向域写入各未来几何点的 horizon | 沿候选未来加载/卸载递推材料状态；现在所有点都用当前发布 + 2 ms forward |
| 载荷分配 | `allocate:20–71` 保留可行原分配，否则有摩擦/法向/零力约束的归一化 wrench QP | 未知真实摩擦、未知真实材料参数下的鲁棒可行性 |
| WBC | `_solve:179–187` 注入法向 cap，保留其余原行 | 完整非线性 hold 的真实可达性 |
| 材料位移目标 | `normal_reference:189–202` 对 target/measured 用同一关系反解 | belief 无法解释 measured 时仍需新模型身份，而非任意 clip |

`allocate` 已记录加权 G 的 SVD、rank、未受约束目标、受约束目标、requested/achievable wrench 和 slack。W61 的病态无界 `lstsq` 目标不是尚待修的空白。当前 ridge=1e-4、力矩以 .25 m 换算、力以体重归一化；不应再做一次只有 try/except 的“修复”。

当前 incoming preload 下界 `.1 mg` 仍是硬分配要求（`w62_common.py:150–177`），这与真实 material/torque limit 不同，可作为兼容性设计候选；但若放松 preload，不能伪造 measured load-bearing 或允许未达到支撑门槛的交接。

### 3.2 真实硬限与局部执行预测需要分开

`scripts/s1_w54_f_r52_backend.py:664–714` 的原 190 行约束包含浮基动力学、平均执行力矩、hold 开始时 mapped input 与力矩交集、其余九个 force evaluation 时刻力矩、摩擦、逐足力恒等/域、连续与半隐式关节可达域。

局部模型为：同一位置命令保持 2 ms，十个时刻 t_k = 0…1.8 ms；

`u = q0 + (tau0 + 5 v0) / 60`；

`tau_k = tau0 − 60 t_k v0 − [5 t_k + 30 t_k(t_k + .0002)] a`。

该模型冻结当前 M/h/J、用常加速度近似；源码和原 manifest 都明说不是 exact nonlinear hold guarantee。任务的身体、足端、姿态、force tracking 已经是加权最小二乘软目标。简单新增一个平方惩罚 task slack，可能只是把现有目标改写一遍，不会解除真正冲突的硬行。

W63 应区分：保留真实 actuator/joint/material limit；改进**应用时刻状态**及确定队列的约束映射；对未知外载引入有观测依据和界限的 disturbance model；对参考、预加载偏好、接触切换速度建立明确优先级。不能给 actuator range 或真实关节范围一个可无限放大的“安全 slack”。

### 3.3 C0 的参数固定，状态并非不变；A 还没统一接入此接口

`scripts/s1_go2_r11_policy.py:345–366` 用 `experiments/tm02/r2-multihistory.json` 名义参数建立 observer，使用固定 PANN。`scripts/s1_w57_material.py:76–115` 用已完成十个子步和实测法向力发布状态。`scripts/w62/motion/world.py:93–96` 修改的是 plant 的 held-out material law；observer 仍为名义关系。

所以“C0 还是冻结名义材料”对参数是对的，对状态则不对。把 A 的 NNLS/神经替代接入 common 必须同时替换 forward force、inverse、tangent、free recovery、admissible domain/uncertainty，MPC/allocation/WBC必须一致；不能只把一个预测 force head 接到 C 的 cost，保留另一套 inverse 再称 unified model。

`scripts/s1_w60_cpu_observer.py:27–46` 的 CallMarker 是 mmap 当前调用诊断/SIGUSR1栈，不是因果性的独立证明，也不是 timeout。因果性由 packet 窗口检查和完成子步决定（同文件 `127–164`、W57 completed 逻辑）。`scripts/w62/m1_execution.py:15–53,73–107` 是原 FP64 packet 精确缓存与 E collector 包装，没有把真值作为在线材料输入。

## 4. D：21 个失败、原矩阵证书、偏载性能的正确解读

权威结果：`.../w62/control/d-scientific-outcome.json`。E30 50 格中 29 pass、7 technical、14 被上层统称 physical_material_failure；29 个条件 E60均通过，共79闭合回合，其中75新回合、4个等价C0名义复用。不要继续沿用早期75/25快照。

### 4.1 实际失败类别

| 扰动 | 原 QP 可行但求解失败 | 有硬不可行证书 | body_fall | invalid_contact | 真正进入材料区 |
|---|---:|---:|---:|---:|---|
| load | 1 | 0 | 0 | 0 | 该失败进入了 |
| delay-bias | 1 | 5 | 1 | 3 | 10/10 未进入 |
| combined | 0 | 0 | 4 | 6 | 10/10 未进入 |
| 合计 | 2 | 5 | 5 | 9 | 仅 load/B 该格进入 |

完整逐格 source commit、原 reason、身体最低高度、关节越界、5 kHz力矩、mapped/applied error 保存在 `d_failure_classes.json`。此处“停止时刻”是原回合记录的首个终止条件时刻，不是已经定位了最早的因果异常时刻。

combined 明细：

| 方法 / case | 停止 s | 原 reason | 最低 body z m | mapped/applied RMS rad | 最大 mapped/applied 误差 rad |
|---|---:|---|---:|---:|---:|
| base / A | 3.1968 | invalid_contact | .126992 | .03020 | .51593 |
| eso / A | 3.2080 | body_fall | .118444 | .02100 | .43540 |
| geometry / A | 3.2046 | invalid_contact | .120227 | .02984 | .60534 |
| phase / A | 3.1820 | body_fall | .119100 | .02179 | .55272 |
| geometry_phase / A | 3.1970 | invalid_contact | .125991 | .02394 | .41275 |
| base / B | 3.1510 | invalid_contact | .131076 | .02192 | .47225 |
| eso / B | 3.2980 | body_fall | .119182 | .02766 | .48756 |
| geometry / B | 3.1944 | invalid_contact | .123202 | .02496 | .50779 |
| phase / B | 3.1990 | invalid_contact | .130684 | .01745 | .44881 |
| geometry_phase / B | 3.2580 | body_fall | .118687 | .02300 | .46039 |

全部 combined 的 actual_material_loaded=false、最大 base x 约 .336–.374 m，未达到软区；它们不是 material_domain_exit。非法接触原记录均为 `[[0,13,0,1]]`。`s1_go2_r11_runtime.py:110–121` 将世界地面与未获准身体接触列为 invalid，`879–886` 立即停止或在高度<.12 / tilt>1.2时判 fall。未核原模型 geom 名称前，不进一步凭编号断言它是哪个 trunk collision geom。

### 4.2 7 个技术失败的证书复核

读取每格原 190×30 的 P/A/q/l/u 小文件并核对发布 SHA-256；只复算已保存 primal/Farkas witness，不再重解 QP。脚本 `verify_w62_qp_witnesses.py`，输出 `w62_qp_witness_verification.json`。

| 格 | t s | 独立复核的数学类别 | 原约束证据 |
|---|---:|---|---|
| base/load/B | 9.614 | 原 QP 可行，数值失败 | 已存 HiGHS primal 最大原行残差 5.80e-14 |
| geometry/delay/A | 3.320 | 原 QP 可行，数值失败 | primal 最大原行残差 9.66e-13 |
| base/delay/A | 3.150 | 硬不可行 | 正 Farkas 乘子，λᵀb=−18.86316647 |
| phase/delay/A | 3.208 | 硬不可行 | λᵀb=−6.68811215 |
| geometry_phase/delay/A | 3.946 | 硬不可行 | λᵀb=−2.00209236 |
| eso/delay/B | 3.192 | 硬不可行 | λᵀb=−10.51566630 |
| phase/delay/B | 3.696 | 硬不可行 | λᵀb=−18.47146767 |

五证书的 `||Bᵀλ||∞ ≤ 2.26e-17`，乘子非负且归一化和约1。`native-certificate-devices.json` 的359行是把上下界拆成单边不等式后的行数，原 A 是190行，不应混淆。

Farkas 涉及 mapped_position_input_at_hold_start、floating_base_dynamics，也涉及摩擦、非活动脚零力、连续关节可达性；geometry_phase/A 还涉及 hold 内其余力矩约束。证书不是最小不可满足核，更不是独一无二的因果证据，不能写“只要把这两组行改软就解决了”。全部六个 delay 技术停止原矩阵没有有限正材料 cap：活动脚是刚性/无穷上界，非活动脚为零，进一步排除“材料 cap 太紧”作为这些 tick 的解释。

两个可行 witness 的加速度幅值可以很大（最大约4702和2577 rad/s²或混合广义加速度单位），所以“某个瞬时 QP 可行”不等于“有稳定安全长轨迹”。base/load/B 在线原残差 .00478376，高于 .00240737容差；保存原冷启动、reduced冷启动、前一ambient primal+零dual重放仍都是4000迭代。当前保存没有重现原177个语义匹配 dual 的具体值，因此不能声称已经逐字节重现在线 warm state。

### 4.3 D 的方法改的是任务目标，不是强塞软地法向零加速度

`scripts/w62_task_dynamics.py:48–60` 的 chart：sticking保留两个切向方向；sliding只取滑移横向方向；仅刚性法向入chart；软法向不入。`104–105` 明确只改 objective，未添加 Jc qdd 的硬等式。这与旧 `w61_natural_wbc.py:87–89` 追加硬接触行不同。

这个选择允许软材料发生法向变形，方向上合理，但“完全物理正确”过强：chart仍是局部接触/滑移模型，几何、速度、接触切换、未知摩擦都有误差；sliding横向基随速度变化的漂移项也值得专项推导，尚无证据其为当前主因。ESO 从相邻实际 qvel 差与上次求得 qdd 比较（`89–107`），并未显式从 delayed applied command 的执行模型计算创新，容易把执行时间错位也吸收到 disturbance 中。

### 4.4 偏载 B：速度/能耗改善与冲击变差并存

同一前缀9.614 s、运动7.612 s、共同距离1.87166646 m的正式对照：

| 方法 | 速度向量 RMSE m/s | 等距绝对关节功 J | 20 ms force-rise peak P95 N | 累计滚动滑移 m |
|---|---:|---:|---:|---:|
| base | .194788 | 218.4918 | 119.8220 | .120243 |
| eso | .130102 | 205.6777 | 207.3727 | .091386 |
| geometry | .155946 | 215.4913 | 170.1400 | .097166 |
| phase | .124337 | 203.7250 | 207.9529 | .089400 |
| geometry_phase | .135352 | 203.7877 | 199.2860 | .091940 |

“208 N 降到120 N”把方向读反了。四种处理的后续 E30/E60通过，base 在9.614 s技术停止，属于有价值的多目标改进/退化结果，不能只挑速度或只挑冲击定胜负。

### 4.5 delay/combined 的下一步必须符合实际扰动实现

`scripts/w62_perturbation.py:32–43`：initial stand缓存当前命令；moving时施加上一次控制tick的command，再加固定position_bias；没有延迟观测。`5–29` 的偏载是外加重力 wrench及偏心力矩，而非改机器人质量矩阵；friction是改floor/feet geom摩擦。应准确描述扰动身份。

base/delay/A 在停止前 body最低 .155735 m，关节范围最大实际越界 .004412 rad，hold预测与实测力矩 RMS 1.7753 Nm，mapped/applied command RMS .03025 rad、最大 .71186 rad。相比固定偏置 .008/.012 rad，这说明执行队列/反馈变化的错位不可忽略；但要区分 delay-only、bias-only、组合，不能仅由误差大小宣称已证明唯一病因。

**建议先实现已提交队列驱动的应用状态预测：** 用当前因果state和已经确定将执行的旧command推进到新command实际开始时刻；新WBC使用该状态的 q/v/M/h/J、预计contact chart、force point与同一hold模型；完整记录队列序号、issued/applied时间、预测/实测状态残差与每个硬行margin。未知偏置必须从已完成数据识别，真实标注只能做离线oracle对照。确定队列不是未来真值。若接触可能在等待中切换，应按候选chart或不确定性处理，不把当前支撑集视为已知未来。

硬不可行分支应研究如何**提前避免进入**该状态及记录不可行证书；数值可行分支研究条件、尺度、persistent solver与primal/dual语义转移，两者不能统一成增加迭代数或放宽安全限。

## 5. C：权限确实存在，模型与执行之间才是关键断点

### 5.1 权限与对照已经做到了哪一步

`scripts/w62/motion/planner.py:137–162` 直接选择 nominal/hold/guided 模式。`scripts/w62/motion/b0.py:70–120` 消费该决定、改变liftoff timing与swing落点，但保留实际handover门。`planner.py:164–174` 把选出的350 ms force sequence用 `1e-4 ||f−f_pref||²` 注入实际MPC。

该权重是原force regularization `1e-5` 的10倍、与force difference `1e-4` 同数量级，不能脱离完整Hessian和单位判断无效。当前C latent是16维force参数，并不是直接连续优化所有落点/支撑时长；mode=hold返回固定75 ms，其余用固定TRANSFER。扩展到连续直接权限是新action接口，需要同样的投影和各层约束。

首个C决定 A6.056 s / B6.136 s，并非20 ms MPC重算边界，所以当下MPC/WBC/command差为零不是没有权限。现有日志明确记录intent→MPC→allocation→WBC→command→measured与20/100/350 ms，不应再做一轮只有当前tick零delta的检查。

例：A multistart-candidate首决定intent差10.4208 N，当下实际链为0；20/100/350 ms实测force差约 .3087/.9377/60.9788 N。planner reset vs shared history首intent差.01213 N，实测后续.001335/.003726/.090903 N。后一差小，说明这一个候选history干预的控制灵敏度小，并不直接等于物理材料无效。

### 5.2 C 的预测对象和实际执行不相同

`scripts/w61/mpc/problem.py:105–178` 以及 `w62/motion/planner.py:52–113` 生成SRB状态12维、固定候选接触时序、16维force latent、KV/线性切线和每脚静态Jacobian torque proxy；它不是完整articulated dynamics+十子步PD hold+未来接触切换的求解器。共同C0 cap仍来自当前发布状态的2 msforward，未来候选加载/恢复没有同步传播到common cap。private/reset history只干预planner bank的历史，common observer/cap依旧保留历史；这些标签不能宣称清空了整个物理/观察系统记忆。

A c-hybrid shared candidate、response=base的16 s原查询：

| 量 | 结果 |
|---|---:|
| 任务 | task_unmet |
| home error | .0144386 m |
| 绝对关节功 | 261.6026 J |
| 滑移 | .135746 m |
| decisions / evaluated candidates | 57 / 3280 |
| intent→MPC差 P95 | 63.2424 N |
| MPC→allocation差 P95 | 41.2393 N |
| allocation→WBC差 P95 | 37.9064 N |
| WBC→measured差 P95 | 48.0255 N |
| requested→achieved net force norm P95 / max | .828818 / 11.2004 N（该指标仅取 wrench 的前三个力分量，非完整六维 wrench） |
| feedback P50 / P95 / max | 57.128 / 134.974 / 4754.869 ms |

同一比较的 CPU QP A完成、home error .006778 m、work273.6801 J、slip .140402 m；所以hybrid较低功/滑移伴随任务未完成，不能叫综合胜出。首次JIT导致max极高，不能拿该max代表稳态，但P95仍不满足20 ms/2 ms。

`component-interactions.json` 的 A×C A格 `[frozenCPU, adaptedCPU, frozenHybrid, adaptedHybrid]` 是 `[complete,complete,unmet,unmet]`；B四格都unmet。B×D的短A格 `[libraryBase,B1Base,libraryGeometryPhase,B1GeometryPhase]` 为 `[complete,unmet,unmet,unmet]`；B四格都unmet。这里是既定16 s查询，不应混同原长回合D qualification，更不能说组合已证明优于底座。

`absolute_held_torque_mean_error` 约1e-15 是预测hold序列与其平均力矩的代数一致性；它不是预测力矩与真实plant力矩的测量误差。真实测量误差应使用 D reducer 的5 kHz对齐指标（`w62/d_measure.py:154–196`）。

### 5.3 推荐的C下一步

先统一“预测何种执行结果”，再扩大候选数。候选应预测经相同allocation/WBC/命令队列之后的20/100/350 ms状态、力、接触与任务成本，同时输出可行性/不确定性。以冻结同一因果prefix的一次动作干预、相同后续策略做局部pair验证，避免用整条策略都不同的16 s成本硬给第一步预测贴标签。

`1e-4`权限可以做小型有判别力的消融：0、现值、按已归一化任务曲率/敏感度选择的较强值，记录每层计划差、投影改变量、活跃约束和实际响应；不要把调大权重当已证实答案。直接force bias/落点/支撑时长必须经同一个执行层验证，记录requested/projected/applied三者，新身份不得覆盖旧C结果。

## 6. GPU projection：已证实什么、不能外推什么

源码 `scripts/w62/projection/{extract,system,kernel,measure,common}.py`。输入来自冻结 F16v4 train/dev forks，未用final/factorial为训练标签。每个测得state构造native/release两种chart，重建原190×30 QP（动力学、10点力矩、关节、摩擦、C0 material cap），等式消元+Cholesky白化，打包约196×24的reduced inequality，64步ADMM/rho=.22，候选共530 actions×2visibility×3scenario×3phase，再加native。

### 6.1 可复核的吞吐结果

`.../w62/gpu-projection/matched-device-comparison.json`：

| 冻结chart | 两状态 program数 | CPU 2线程 s | GPU s | 倍数 |
|---|---:|---:|---:|---:|
| native | 19,082 | 2.06848 | .047686 | 43.377 |
| release | 19,082 | 2.09171 | .0430152 | 48.627 |

该定时包含该批次transfer，但不含原CPU组装/分解。它说明适合批处理的算子快，不说明单个在线动作可在2 ms甚至20 ms内完成完整loop。

`operations/dedicated-gpu/CF/measured-grid.json`：148个forkcases，79实际处理、69重复identity被已有计算覆盖；3995去重前state rows、76,232,590 programs、峰值4,874,001,920bytes、约199.911 s；7990 charts中7968有admissible winner，861存在both admissible且改变winner。native OSQP对记录force最大L2差1.163e-6 N。数字很有价值，但不是7623万次真实物理实验。

`gpu-projection/chart-throughput.json` 的fused并不稳定更快：50 states时serial3.002/fused2.358 s（1.273×），52 states反序时fused2.451/serial2.437 s（.994×），fused约两倍内存。因此保留serial是基于测量；不能以GPU空闲为理由强制加宽所有内核。

### 6.2 可行性、最优性、价值预测是三件不同的事

`kernel.py:140–152` 重建原约束primal violation，包含常量行；它能审查一个候选是否满足该冻结state下的原线性行。固定64步ADMM并没有每候选独立KKT dual/gap最优性证书。`165` 的cost为geometry项与projection距离等，不能把其排序自动等同未来真实任务成本。

只读复核现有74个同prefix实际pair：native及release各有74个both-certified，预测成本差符号与实际成本差符号一致各41/74；若只取abs预测差>1e-6，则47对中28一致。这里阈值是审计展示，不是新的预注册显著性检验；许多预测差约3e-8，实际成本还包括后续不同policy动作，不能把41/74当已完成因果精度benchmark。它足以说明**当前证据不支持直接替换在线C**。

GPU下一步应先做较小在线候选集的可行筛选/投影，持有最后一个已验证可行解或显式停机路径，记录组装、分解、队列、kernel、回传、原约束验证全链路；预测价值模型另行用匹配干预校准。不要在projection里静默改真实torque/joint/material上界。

## 7. 材料恢复时间、域上界活跃性和任务信号

### 7.1 当前 reference 的自由恢复应按零应力消元计算

依据 `src/tm02/reference.py`、`src/tm02/s1_material.py:20–26,45–119` 和 `experiments/tm02/r2-multihistory.json`：

`Ce=3K_eq Pvol+2G_eq Pdev`，`Co=3K_ov Pvol+2G_ov Pdev`；零应力释放时 `e=(Ce+Co)^−1 Co q`，小应力时 `V=V0`。

内变量衰减算子为 `L = V0^−1 Co [I−(Ce+Co)^−1Co]`，等价能量Hessian的Schur消元。名义K_eq500、K_ov1000、eta_K400给λ_K=.833333/s、τ_K=1.2 s；G_eq300、G_ov700、eta_D200给λ_D=1.05/s、τ_D=.952381 s。固定应变的2.5/3.5每秒是另一种边界条件，不可冒充自由恢复。

有限应力粘性因子 `.1+.9 exp(−||σov||²/a²)` 在[.1,1]，因此是非线性恢复；小应力尾部最慢，不是全程单一指数。名义小应力连续模型在6.955 s后的两个模态比约.0030402与.0006737，离散隐式步进有小差别。该结论是当前实现的代数性质，不代替原论文参数单位的作者确认，也不推出每个真实接触面积/未知材料都没有有用记忆。可复算值见 `reference_recovery_algebra.json`。

### 7.2 原应变域cap在代表性软地窗口远未活跃

已经取 C0 E600 A/B 各自7–8 s、100–101 s、300–301 s原500 Hz控制成员（共6个窗口，每个500 ticks）。其中 A 的前两个窗口共有1817个“active且finite positive cap”的足tick，B为1765个，合计3582个；cap约1159.92–1221.78 N；四个有软足窗口的实测force最大分别140.40、130.49、135.71、125.90 N，实测/cap最大依次.11914、.11063、.11531、.10665；target/solved/measured在3582个足tick中均没有达到cap的99%。A/B的300–301 s窗口没有这种active软足。精确数据与成员来源见 `force_cap_activity_samples.json`，每个成员均经ZIP CRC和本地SHA-256记录。

这些是选定窗口，不能宣传为全部600 s的活跃比例。也不能由cap不活跃推出材料刚度/迟滞对控制没有作用：cap表示原应变域上限，切线、沉降、恢复与落点历史仍可能改变response。它说明下一轮应先量化**目标行为能否实际激发可识别且影响决策的材料记忆**，不应为了制造“NNLS很有用”的差异去软化plant硬域或改真值材料。

## 8. 下一轮适合成组推进的工作包

这些工作可以并行开发与离线检查，但共同接口冻结后再合并闭环；不能把六条线都等待一个大模型训练，也不能各自改安全域后假装同底座。

| 包 | 可落地位置 | 产出与判别门 | 明确不重复/不混淆 |
|---|---|---|---|
| 执行时刻一致性 | `w62_perturbation.py`、`s1_w54_f_r52_backend.py`、新的W63应用状态provider | 队列可审计、current→application→hold状态/力矩/关节余量预测；delay-only/bias-only/组合；进入材料前也必须通过 | 不给观测凭空加延迟；不放松真实actuator/joint limits；2tick另登记 |
| 数值可行分支 | `w62_reduced.py`、`w62/d_failed_wbc.py` | 仅两可行原矩阵先验证持久结构/按物理行归一化/完整primal+dual重放；KKT及每组原行残差 | 不把5硬不可行也叫solver bug；不盲增maxiter；简单白化已失败 |
| 任务兼容与D | `w62_task_dynamics.py`、`w62_common.py:150–177`、handover接口 | 明确软任务优先级/单位/预加载可调范围、冲击指标与参考slew；相同扰动窗口多目标对照 | 任务本已soft，不能只另加等价平方slack；不能伪造contact/loadbearing |
| 共同材料provider | `w62_material_force.py`、`w62_common.py`、A因果模型 | 统一force/inverse/tangent/recovery/domain与不确定性；已完成数据的短预测门；nominal与adapted双身份 | 不直接指定NNLS必胜；不把truth/未来状态作为在线输入；不改plant创造优势 |
| C执行预测与GPU | `w62/motion/planner.py`、`w61/mpc/problem.py`、`w62/projection/*` | matched-prefix局部动作干预；20/100/350 ms预测校准；小candidate实时全链路计时；GPU只先做可信可行投影 | 已有20/100/350与multistart；不重复“是否有权限”泛smoke；43–48×不是在线证明 |
| 严格效应量与组合 | query/fork接口及最终评价 | 以实际重叠面积/恢复间隔/任务到达误差等连续量分析；满足相同目标前提再比较工作/冲击/滑移 | 不让一次跨0阈值把极小面积变成大叙事；不混合新common与旧身份结论 |

### 8.1 已失败/已完成，不应当作全新方案的项目

- 原材料cap进入MPC/allocation/WBC/inverse、bounded wrench分配、SVD/rank与requested/achieved记录：已完成。
- 等式消元：已闭环并正式过长阶段；不是只做8个矩阵的纸面方法。
- W61原8个失败矩阵的reduced replay：5 solved、2 solved inaccurate、1仍maxiter；简单reduced-Hessian白化开发臂7 maxiter、1solved inaccurate，不能当未试过的默认良方。
- W62 D两可行矩阵的原cold、reduced cold、previous ambient primal+zero dual重放：已做且都4000；下轮需要不同机制或补全原dual状态，不能无理由重复。
- C multistart、history shared/private/reset、candidate/clock预算、20/100/350实际响应、A×C/B×D短组合：已有，结论需要吸收。
- GPU固定state原行投影、native/release两个chart、CPU/GPU同算子对照、fused/serial对照：已有；新问题是动态预测与在线集成。
- W59、W61、W62底座资格和既有正式query不应重跑以“证明还活着”；任何改变common force law、action接口、执行预测器、solver接受门都必须有新身份与自己的必要阶段门。

### 8.2 底座冻结与安全边界

冻结旧源码/合同/数据哈希与已完成对照。保留现有原机器人、plant、足接触几何、物理dt、关节/actuator真实范围、材料`.02`应变域、原任务定义与实测handover门。控制器的先验/预测器可以改，但用新identity并报告其误差、投影改变量与真实输出；“用模型预测替换某个硬限制”必须指明它只是控制预测约束的重构，不能变成改变真实安全边界的暗门。

源中的 no-deadline 规定应继续；无墙钟到时强停。GPU/CPU并行宽度由实测吞吐/内存/尾时延门选，不以显存必须填满为目标。后台任务的预算、样本数、物理终止条件和阶段门是实验设计，区别于任意完成时间。

## 9. 阅读与未覆盖范围

已逐文件阅读/审查：AGENTS新顶部与W62研究合同；W62实际index及控制/运动/projection主要结果；`w62_control_backend.py`、`w62_common.py`、`w62_reduced.py`、`w62_material_force.py`、`w62_task_dynamics.py`、`w62_perturbation.py`；W59→W54关键继承/执行/约束部分；`w61_natural_wbc.py`；`w62/motion/{world,b0,orbits,planner,compare}.py`；`w61/mpc/problem.py`；`w62/projection/{extract,system,kernel,measure,common}.py`；`w62/d_{science,measure,failed_wbc,accounting}.py`相关段；`s1_go2_r11_{runtime,policy}.py`相关执行/材料段；`s1_w57_material.py`、`s1_w60_cpu_observer.py`；`w62/m1_execution.py`；`src/tm02/{reference,s1_material}.py`；原7格小矩阵及solver failure/manifest；选定E600原控制chunks。

没有声明逐字节通读全仓库或全部大原件；本子任务没有完整重看所有视频（根代理负责）、没有独立重复A/E/F全部统计（实验代理负责）、没有重跑物理、没有验证真实机器人/NX、没有验证文献模型的所有原始单位归一化。报告中未确认的滑移基漂移、最早故障因果、实际部署实时性与未见材料鲁棒性，均保留为待检验边界。
