# W59→W61 独立实验审计笔记

审计范围：E 学习及最终评价、A 材料/模型补充、F 联合训练、CPU/GPU 执行证据；B/C/D 的代码审计和视频由其他成员承担。仓库 `repository root`，所见 HEAD `1fd85c6c64dcbca81076733ed79718b03ccd4fa5`。这是只读复算，没有启动训练/物理仿真，也没有修改仓库。

下文 `W61/` 简写为 `results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/`，`E/` 简写为 `W61/learning/e61-hybrid-m1-01/`。路径均相对上述仓库。最新 HEAD 的 2026-11-30 20:28 变动是归档回执，科研总索引 `W61/index.json:2` 的观察时刻仍为上海时间 2026-11-30 00:00:16。仓库静态无活动任务回执不等于此刻服务器实时进程检查。

可重复计算文件：`recount.py`；输出 `experiment_counts.json`。脚本读取 canonical `train-%03d.json`，拒绝把重试别名、失败批和 summary/physical 两份回执重复计数。

具体读取/解析清单另存 `/workspace/scratch/273b98a619d8/experiment_audit_read_manifest.json`：441个核心文件、2,641,310字节，保守只列可确定的本次E/F和主上下文源；A材料详细源及日志覆盖另见下文。程序解析不等于声称逐字节语义理解。

## 1. 审计结论

S1 已经有**有身份、有范围的稳定运动基线**，不是还停在完全不能走。但“普通行走稳定”“固定足印的材料记忆机制成立”“学习方法优于简单基线”“同组件联合训练优于分开训练”是四个不同问题。W61 对第一点增加了很多证据，对后三点尚未给出可靠正收益。

- 40 个 W61 原路线短资格回合全部通过：20 E30、20 E60。其中 4 个来自 v000 零 actor 基线，36 个来自 9 个达到 8192 的头。这里没有 W61 E300/E600。
- 72 个固定足印长回合实际落地，59 个完成全部 23 次身体穿越并回家稳定，13 个技术中断。59 个完整回合机制均不合格，不能把这 59 个写成跌倒，也不能把长机制任务等同原路线 E300/E600。
- 正式 E 九头仅七头达到 8192；完成 59392/73728 个 distinct real used。额外 Fisher 消融另有两个完整头，不能把其并入正式九头再宣称九头完成。
- F 已经有真实 support→有限适配→当前候选真实 query→黑箱外层更新，实际 48 对、96 次真实 query，simultaneous 有 12 次 A/C 同时改变。它已经超过接口占位，但任务只有 0.36 秒 support 加 0.76 秒 query。所有方法在两种 unseen 材料上的结果均是每臂 3/6 horizon 完成，joint 的总成本反而较差。
- 材料适配比冻结 PANN 有离线改善，但 support=4 时经典 spectrum NNLS 优于学习的 low-rank response。固定控制闭环里轨迹差异非常小。50k 世界模型的长时域补评已执行，结构模型仍发散，黑箱模型有限但误差大；不能把上一轮“还没评估 50k”的事项原样再列下一轮。
- 并行已实测到 16 物理槽峰值，14 个全长任务的窗口可用，之后因资源与任务耗尽回落到 6。不存在“从来只跑两条”的事实，也没有证据说明 6 是最优常数。GPU 包装原材料本构未获得完整采样加速，CPU 精确实现和录像后处理则取得了实际收益。

因此下一轮应同时推进**可靠执行、能实际发生的机制任务、可用短视界模型、真正在线适配、匹配学习比较、扩大联合训练任务**，用共同冻结对照和共用调度池串起来；不能直接以“多开九个训练头”代替上述问题的解决。

## 2. W59 的基线身份和未完成事项

源：`results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/reviews/W59-review/handoff.json`（已读完整）；`docs/S1_W59_REVIEW_20261128.md`；冻结审计身份 `c8378beae4be371eb4f104782b75e5d295b6f59a`。

| 身份 | A 原资格 | B 原资格 | 应如何使用 |
|---|---|---|---|
| W59 B3 确定控制器 | E60 | E60 | 内部无学习控制 |
| W59 Fixed-action | E60 | E60 | 简单固定动作比较 |
| W59 PPO5901 evaluated N4096 | E60 | E600 | 明确学习 checkpoint 的历史参考 |
| W59 PPO5902 N8192 | E60 | E60 | 第二学习 seed 的历史参考 |

PPO5901 的训练累计到 5888，但被评价的是 N4096，不能改名 N5888。其 B/E600 在 471.444 秒完成十个合法往返，余下 128.556 秒为资格保持；不能写连续走了 600 秒。更早 W56/r60 A/B 各有完整 E600，见 `AGENTS.md:78`，但不能给 W61 新控制器或新学习头借资格。

W59 完成 400 个尝试，71,513,710 个 plant substeps，14,302.742 秒模拟。distinct used 14336，56 optimizer batches，638 accepted actor steps，896 real critic steps，imagined=0；四学习臂并不匹配完成。24 个机制窗均完成身体穿越/回家稳定，但严格机制 0/24；288 目标中 44 达成，168 无 source、61 有 source 无 pair、15 有 pair 无 match。W61 的主要阻塞是这一缺口继续存在，而不是走路能力从零开始。

W59 归档的模型补评缺口在 W61 已有相当多实际结果；不要继续复制 `handoff.model.final_50k_long_rollout_evaluated=false` 当成当前状态。

## 3. E 真实训练计数和失败边界

源：各 `E/<head>/train-*.json`、`terminal.json`；`W61/index.json`；`E/final-evaluation/parallel-progress.json:4–21,183–188`。复算以 status=updated 且 filename 与 version 一致为准。

| 头 | 正式/额外 | canonical 更新批 | distinct real used | accepted actor steps | critic updates | 状态 |
|---|---|---:|---:|---:|---:|---|
| PPO6001 | 正式 | 32 | 8192 | 323 | 512 | 达8192 |
| PPO6002 | 正式 | 32 | 8192 | 350 | 512 | 达8192 |
| PPO6003 | 正式 | 1 | 256 | 14 | 16 | 下一批 terminal |
| SPO6001 | 正式 | 32 | 8192 | 512 | 512 | 达8192 |
| SPO6002 | 正式 | 32 | 8192 | 512 | 512 | 达8192 |
| SPO6003 | 正式 | 32 | 8192 | 512 | 512 | 达8192 |
| E-score6001 | 正式 | 7 | 1792 | 7 | 112 | 下一批 terminal |
| E-score6002 | 正式 | 32 | 8192 | 32 | 512 | 达8192 |
| E-score6003 | 正式 | 32 | 8192 | 32 | 512 | 达8192 |
| Fisher6001 | 额外 | 18 | 4608 | 18 | 288 | 下一批 terminal |
| Fisher6002 | 额外 | 32 | 8192 | 32 | 512 | 达8192 |
| Fisher6003 | 额外 | 32 | 8192 | 32 | 512 | 达8192 |

正式总和 232 批、59392 events、2294 actor steps、3712 critic updates，imagined=0。Fisher 总和 82 批、20992 events、82 actor steps、1312 critic updates，imagined=0。全部 12 头合计 80384 events，不等于正式计划73728完成。

SPO6002 有 36 个 train JSON，但 canonical 只有32，直接数文件会重复。失败批 PPO6003 train-001 status=`technical_or_starved`，A 已观察39，B128，并未形成下一批256或更新；不能把167补入 distinct_used。

PPO6003 的失败堆栈可直接核查：`E/ppo-s6003/train-001.json`，collect→W59 backend→W54 wbc→W56 soft_reference→runtime physics.py support_reference→inverse，最终 `StanceReferenceInfeasible: requested_load_exceeds_material_domain`。不是 PPO optimizer 发散，也不是 GPU 不足。E-score6001 最后成功006，缺失败007原详细 JSON；Fisher6001 最后成功017，缺失败018原详细 JSON，terminal.json 只给 returncode=1。仅凭这两份 terminal 不可填具体原因。

若干成功批内包含技术中断后续采的 episode。例 SPO6002 v001：B 在 31.510s WBC 4000 次迭代终止，保留 A128/B109 已闭合事件，后续预注册 episode 补19，在原 actor 下构成一个256批次，并保留 bootstrap。它们应算一次批次而不是新训练身份，更不能把未闭合事件充作成功完整 episode。原件与 `independent-dispatch-numerical-recovery.json` 及 daily worklog 对应记录可核。

### 随机数和独立性

W61 已在实际 torch2.8.0+cu128 环境验证 W59 的高32位seed风险：相关种子可落到相同探索流。W61 改为完整身份混合种子、少量独立持久 RNG 并保存状态；审计有6/6独立指纹。源 `rng-purpose-audit.json` 和 `AGENTS.md:19`。因此不要用旧 seed 名称数量直接当独立重复，也不要下一轮重新做已经解决的同一个 RNG 接线问题。F 的3学习seed也与材料实例数量、候选正负查询数量分别计数。

## 4. E 最终评价：112 条记录如何拆分

复算读取112个 `E/final-evaluation/**/*-summary.json`，并以独立路径/ID去重。

| 任务 | 已执行 | passed | mechanism_criteria_unmet | technical_interruption | 累计物理秒 |
|---|---:|---:|---:|---:|---:|
| E30 | 20 | 20 | 0 | 0 | 600 |
| E60 | 20 | 20 | 0 | 0 | 1200 |
| short机制 | 36 | 0 | 28 | 8 | 5198.444 |
| recovered机制 | 36 | 0 | 31 | 5 | 9452.780 |
| 合计 | 112 | 40 | 59 | 13 | 16451.224 |

40 短资格 = v000 零actor A/B × E30/E60 的4条 + 9个8192头 A/B × E30/E60 的36条。E30/E60 通过不单独证明学习贡献，因为初始零actor也通过。

长回合预注册96条：正式九头×8=72，加Fisher三头×8=24。实际运行72条是正式七头56条+Fisher两头16条；剩余24条是未达到8192的三个头被 blocked，并不是跑完失败。全评价中另外12条 E30/E60 同样未启动，所以 `all_cases terminal_without_8192=36`。snapshot 的 `completed=false`、`all_96_verified=false`、`settled_with_blockers=true`、`active_pool={}` 是准确收尾口径。

72条中59完整回合，每条都有23次 body_traversal、home_stable=true、12个目标的body_completed=true。28条short正常168秒、31条recovered正常288秒，共13632秒。13条中断约1019.224秒；其未来尚未到达目标不能与完整回合机制漏斗混作同一暴露率。

### 完整回合目标漏斗

59×12=708个目标；采用互斥分类：

| 条件 | 个数 | 占708 |
|---|---:|---:|
| 无source_load | 308 | 43.50% |
| 有source但无source_target_pair | 265 | 37.43% |
| 有pair但不达匹配门槛 | 35 | 4.94% |
| 达成 | 100 | 14.12% |

`no_source_target_pairs=573` 包括无source的308，不可将573与308相加。仅135个目标有source_target_pair，100个达成。59个完整回合的 achieved 分布：0/12有17条，1/12有17条，2/12有12条，3/12有5条，4/12有4条，5/12有2条，9/12有2条；没有12/12。

若计全72条则864目标/109达成/422无source/715无pair，只有782目标body_completed。这是完整登记分母，不能与全程暴露的708分母混用。技术中断独立成类并保留其全部已发生事件。

这提示两个主问题：指定世界格确实未被源脚有效加载；即便加载了，也常无合格的异脚重访。全球 positive_cross_foot_overlap 很多不代表指定目标有效，比如 PPO6001 A short U1 全局 positive_crossfoot1244、sameleg10413，但12目标只达2个。下一步应画实际脚印和重访时间分布、建立可实现接触几何，再预注册新机制任务；不能事后删无交叠目标或降低12/12门槛，把旧结果洗成成功。

### 13 个技术中断的真实根因

此项由 root 实际 HTTP Range 读取 GitHub Release ZIP 内13个原始 result.json；本审计读取汇总并纳入复算。证据保存在 `interruption_classification.json`；各目录 `retrieval.json` 带URL/member/hash。原始分类：WBC max iterations 8，requested_load_exceeds_material_domain 4，brentq根区间两端同号1。

不能把13个统一称为“WBC数值错误”，也不能全称“完全没有失稳”。SPO6003 B short U2虽最终错误标签是WBC，最低机体高度0.137894m、末0.234659m，存在严重瞬态。相反E-score6002 B short U1在18.814秒结束，最低0.283007m、末0.289829m，支持“仍站立时技术中断”。视觉证据请结合 root 视频检查。

| 头 | 完整机制回合 | 技术中断 | 全部8条累计达成目标 |
|---|---:|---:|---:|
| PPO6001 | 6 | 2 | 15 |
| PPO6002 | 8 | 0 | 13 |
| SPO6001 | 8 | 0 | 11 |
| SPO6002 | 8 | 0 | 18 |
| SPO6003 | 6 | 2 | 9 |
| E-score6002 | 5 | 3 | 14 |
| E-score6003 | 6 | 2 | 7 |
| Fisher6002 | 7 | 1 | 13 |
| Fisher6003 | 5 | 3 | 9 |

这些计数不构成可靠方法优劣排名：失败头缺席、每种方法只有2或3完整训练seed，技术终止暴露长度不同，严格机制全部0。

## 5. F：联合训练已真实执行，但证据的任务尺度很小

配置 `experiments/terrain_memory/w61/joint/forefoot.json:4–10,63–82`，结果 `W61/joint/w61-f-ac-joint-real-v2/result.json:1429–1435,1966–2095`；运行身份 `0a400893e40d129807be490340914fd67429b72f`。

support0.36s、query0.76s；control2ms/physics0.2ms；inner_steps2，search_rounds1，candidates5。固定fitseed6111，训练材料612111/612112/612113，开发612101，unseen612231/612232。四臂 independent、A_then_C、alternating、simultaneous；三个学习seed6181/6182/6183，每个4轮、每轮1对正负query，共48对96query。±共享support，query用各自当前候选。A是材料适配映射，C是状态条件提议头；黑箱antithetic Gaussian目标估计，不是可微真实plant pathwise gradient。

逐条复算：每臂12pairs、24真实query、91200querysubsteps；96query全部完成3800substeps/0.76s。全体query364800substeps、加support物理107.52秒、累计CPU0.35924h、累计wall1276.24秒。simultaneous12对都有A/C非零参数变化，其余各臂每步最多改一块。**真实联合学习管道存在**。

| unseen方法 | 完成horizon | 平均总cost | 平均force RMSE(N) | 平均progress(m) | 失败类型 |
|---|---:|---:|---:|---:|---|
| independent | 3/6 | 9.20262 | 1.60455 | 0.153629 | 3材料越域 |
| A_then_C | 3/6 | 9.20980 | 1.60892 | 0.154570 | 3材料越域 |
| alternating | 3/6 | 9.23891 | 1.55459 | 0.158026 | 材料越域/WBC/非足接触各1 |
| simultaneous | 3/6 | 9.54750 | 1.55058 | 0.162766 | 材料越域/WBC/非足接触各1 |

每臂3/6其实是同一 unseen case0 三seed全部失败、case1全部完成。不是六种独立地形的50%成功，也不是原路线成功50%。simultaneous推进略快、force略好，但总成本最差，且任务失败不降。

8个factorial = two cases × frozenboth/frozenA/frozenC/joint。case0全失败；case1全部horizon完成，但cost为0.69735/1.78451/2.33129/2.35408，joint劣于frozenboth。case0两个含C变化臂材料越域，两个另臂非足接触；不能据此认定“联合一定较优”。扩大F任务需要先保证同组件、同目标、匹配独立/顺序/交替/联合预算，最后在新的独立材料及足步历史上评价。

## 6. A：材料适配、50k补评和后续模型修复

### 6.1 离线coupon适配

源 `results/terrain_memory/simulation/w61/material/result.json`、`samples.json`（这两个路径没有主路径的tm-s1前缀）；运行身份7e17e445…；六分量virgin coupon、本构历史backward-Euler积分，匹配谱基线。

五学习方法×3seed6111/6112/6113，全部240更新。validation只作report，0机器人/硬件episode。support4平均pathRMSE(MPa)：lowrank_response0.73657、isotropicGN0.72935、ANIL1.05479、embedding0.66811、supportGRU1.18119、经典spectrumNNLS0.61199、冻结PANN1.28971。学习方法各72行是3seed×24querypath，不是72独立材料；经典/冻结各24行。lowrank优于冻结PANN，但没有优于经典NNLS或embedding。

因此“更先进元适配已解决材料识别”不受支持。下一步应让经典基线进同一真实闭环、同support/query历史、同估计预算，考察下游约束和代价，而不仅展示离线stress RMSE。

### 6.2 A1 固定控制器forefoot

`W61/material/w61-a1-forefoot-controls-v1/` 有25尝试JSON、24有效result；ordinaryKV612241第一次中断后a02有效，不能只数文件。每条1.12秒，即0.36support+0.76query；targetdisp.112m。

| 适配 | 有效result数 | horizon完成 | 均calibration RMSE(N) | 均cost | 均progress(m) |
|---|---:|---:|---:|---:|---:|
| embedding | 9 | 9 | 8.63524 | .39982316 | .07899121 |
| frozen PANN | 3 | 3 | 8.32817 | .39979735 | .07899324 |
| lowrank | 9 | 9 | 7.28896 | .39976757 | .07899390 |
| ordinary KV | 3 | 3 | 9.06992 | .39984691 | .07898995 |

lowrank平均误差下降，但control cost差约3e-5，推进差仅几微米；不构成实用的闭环优势。某些材料冻结PANN校准误差还更低，须按材料分层而不是只给总均值。

### 6.3 50k主模型已补评

`W61/material/w61-a0-backbones-50k-v1/`：structured/blackbox各3seed、547 origins、6 horizons(.02,.1,.35,.64,1.3,2s)。这是19692个模型×起点×时域组合，不是19692独立起点。

- 黑箱三模型到2s全部547 finite，但footxyz平均误差约.231/.258/.228m；20ms已.038/.040/.044m。finite只是不NaN，不代表状态可信。
- structured20ms约1.8–2.0mm、100ms约6.1–6.7mm，但350ms平均误差34.48/3.41/40.21m；640ms到10^9–10^11m，2s仅269/337/372of547 finite，finite-only均值也荒谬。
- `w61-a0-50k-action-v1/sealed_admission-structured.json`：1tick有12状态72方向，26resolved、46unresolved、12gradientcorrect；按所有登记方向12/72，按resolved12/26。5ticks只有1状态实际被评，更高0，不能把未评写成测得零准确率。blackbox1tick只4状态/24实际方向，9resolved、2correct，按全72登记方向2/72。
- 所有horizon均未获梯度准入；不能在此直接接长想象/路径梯度RL。

### 6.4 A2修复已经做过哪些

`w61-a2-pd-modal-v1/result.json`：547 origins×12 modes=6564；20ms、K60D5，显式谱半径>1为6564/6564，median2.1823/max9.5725；隐式>1为0，median.7644/max.78。它是局部线性PD诊断，不能代替全plant验证。

`w61-a2-implicit-v1/`：三structured隐式推断在350ms把误差降至.080/.035/.042m，但640ms仍严重增长，2sfinite466/473/477of547。`w61-a2-kinematics-v2`、`w61-a2-configuration-v2`用了529 origins，18个因服务器缺某episode binary被排除，不是原547全覆盖；configuration350ms约.026/.036/.031m，2sfinite仅88/126/144of529。某些2s finite-only误差貌似小，主要幸存者偏差，必须同时报覆盖。实现使用CPU MuJoCo FK/配置修正、推断专用，没有可信path gradient声明。

`w61-a2-physical-response-v1/`：三个fitseed6141/6142/6143，1500updates×256=每seed384000 presentations；distinct source是共享144270个真实20mswindows，不能把三次模型训练当三倍新物理。短20msfoot误差.00014–.00047m量级，但640ms域检查失败，1.3/2s仍大误差或非有限。下一轮应该明确模型实际职责和有效时域，先改善100–350ms、接触切换/隐式控制状态/作用力响应，不是继续盲加50k训练或直接2s梯度规划。

## 7. 25核/96GB显存应怎样理解和调度

源 `W61/capacity-20261129/width-selection.json` 及窗口测量、`W61/material/w61-e-packet-throughput-v1/index.json`，主 `W61/index.json` 的 exact_cpu_sampler/second_execution_study。

width最后回执11/29 23:16:37：target6、accepted6、phase resource_hold、currentoccupied0、peakobserved16。末1807秒窗口是idle且无等待/ready/potential extra；不能把最后数字6解释为测得最优上限。

| 接纳槽宽 | 观测秒 | 任务混合 | 模拟秒/墙秒 | 使用CPU核 | min可用RAM GiB |
|---|---:|---|---:|---:|---:|
| 6 | 174.95 | 4long+2train | .32295 | 9.47 | 12.05 |
| 8 | 210.49 | 2long+6train | .69176 | 10.24 | 9.39 |
| 10 | 218.93 | 6long+2curve+2qual | .64403 | 15.24 | 5.01 |
| 12 | 219.22 | 约9.5long+2.5qual | .61353 | 14.11 | 11.00 |
| 14 | 219.01 | 14long | .68947 | 16.54 | 7.51 |

任务混合不同、外部进程变化、采样窗口短，不能直接声称8比14更快。16曾因持续cgroup压力拒绝；后来14/12也出现资源压力。末尾10/8/7回退里 taskmix={}、ratio=0，更多是无任务可测，不能作为有效回归证据。

**下一轮合理方案：六研究方向可并行，不等于强制六个物理进程或六份全资源。** 共用动态物理池，原子双collector两槽；GPU离线训练/模型候选与CPU物理槽分账；先读真实server活跃任务与cgroup/内存压力，在同类任务窗口扩8/10/12/14，可有证据试16，不预先永久占满。保留其他项目余量。不能为提高显存占用而多开无用训练。

GPU原材料packet试验：prefix12speedup.963、full0 .981、full1 .984，全部net_gainfalse/productioneligiblefalse。部分同输入force差仅6.49e-12，但闭环A qpos最大偏差.04236、GRF154.65N、event time14ms，严格轨迹等价并不全成立；GPU微批固定成本和数据迁移抵消收益。生产保持CPU有证据支持。

精确CPU sampler完整pair约1.330×、nativeE301.373×；后续向量CPU train/curve约1.302×、native1.212×；NVENC录像上传约2.598×curve和1.608×native。渲染在物理槽释放后进行，符合避免占用稀缺物理资源的安排。训练某批每个2ms控制步实际wall median7.3ms，fulltick42ms；优化后样例4.7ms/21.6ms，仍非500Hz实时。96GB GPU不代表可把不可并行的闭环控制自动转成高吞吐GPU任务。

## 8. 建议下一轮的成组问题

下面是研究设计建议，不是已运行事实；应由 root 与代码审计/论文结果合并后给出版本化合同。

1. **执行可靠性包**：针对8WBC、4材料负载逆解、1根区间分别用已保存失败状态/QP/参考量定位，再设计有具体改动的新身份。记录残差、约束活跃、力矩饱和、材料域距离和机体状态；不能只把max_iter调大或异常吞掉。随后同身份A/B原E30→E60→E300/E600，保留零actor和冻结历史参考。
2. **机制可实现性包**：将指定世界格覆盖、source加载、异脚pair、清空恢复时间、响应收益分成逐层漏斗。固定脚印目标和任务速度，预注册几何保证有可比机会的重复路径；提供full/private-blind/fixed-material对照。旧708目标负结果保留，所有改门槛/路线必须新版本。
3. **模型职责包**：同数据/同起点下比较隐式PD/接触模式/配置投影/物理响应残差与经典短模型，把准确性、覆盖、方向/排序、计算延迟同时报告。明确100–350ms模型用于候选筛选还是路径梯度；不因finite就准入。
4. **材料闭环包**：经典NNLS、PANN、embedding、lowrank等匹配support、query、算力，至少跨足步/不同加载历史和恢复时间，评价下游真实cost与约束。不要只重复1.12秒几微米轨迹差。
5. **学习匹配包**：先冻结可靠共同backend和与机制相关动作/奖励；每算法独立3seed，错误和不足预算头完整留在总分母。新身份可接续兼容权重但不能把更换后端后的预算/资格假称原始同身份；以新对照包说明。真正比较distinct real events、物理秒和CPU小时，actor steps按算法语义另报，不相等并非自动不公平。
6. **联合训练扩展包**：F现有四臂与2×2结构有用，应在共享同组件后扩至真实多步接触任务，让参数变化影响后续support/query和实际闭环目标。保留训练/开发/终验三分，case0材料失败先作为开发诊断，在新unseen材料做最终比较。联合臂更快但cost更差的事实必须留下。

并行的意义是同一轮解决互相关联的几个已识别瓶颈，而不是一线修完无限等待另一线，或同时改变六模块后无法归因。可以在六独立worktree中并行实现/离线回放/批量模型拟合，重物理由同池动态安排；每条完成可交付证据后进入预注册交互/资格阶段，避免人为“做两次就停”。保留有限科学工作量与明确数值/物理终止；不设后台墙钟完成时间。

## 9. 工作流与每日记录

`AGENTS.md:25,41,68,188` 已反复规定 `deadline=null`、`wall_deadline_enabled=false`、`kill_on_conversation_end=false`；无到点kill、对话结束不kill。新计划必须继续具体写入启动命令/配置，而不止口头说明。用户这次明确不要GitHub交付后的电脑二次归档；11/30既有H盘归档属于历史操作，不宜继续安排同一步骤。

唯一每日文件已经存在：`docs/S1_DAILY_WORKLOG.md` 9550行。应在此增补逐日总结/重要事件，不能再新建另一套“daily”分裂事实源。建议当天首部列：目的、实际修改、任务/身份/代码SHA、计划和实际预算、解决的问题、负结果/新阻塞、为什么改变方向、下一步；详细逐事件记录置后。现有大量每分钟execution快照有审计价值，但不能替代人可读的日总结。

## 10. 读取覆盖、证据边界与未覆盖

明确已读完整：AGENTS.md、W59 handoff、W61合同、关键配置、W61总索引、parallel-progress、capacity width-selection、F result。E训练所有相关train JSON和112final summary通过程序完整解析；逐头异常/最后成功记录人工读关键字段和堆栈，避免只转述README。A coupon/sample/前足/50k/implicit/kinematics/configuration/physicalresponse结果分别批量解析与抽读。附脚本保存复算规则和原输出。

`docs/S1_DAILY_WORKLOG.md` 已检索重要标题、首末段和多处非自动事件，未声称语义逐字理解9550行重复快照。W61主计划读到各研究线与执行策略，部分长tool输出有截断；root负责完整上下文。未独立读取全部历史W1–W58原始二进制、全部Release的数百GB原件、全部视频帧；这项任务无权声称“每一个字节均已理解”。B/C/D源实现及全历史由其他成员负责。

13最终中断原件由root下载核查，本笔记基于共享的实际解析文件，并明确其来源。E-score6001训练失败007和Fisher6001失败018原详细终止原因尚未在本审计确认。W61 A2的529/547覆盖缺18原因按现有结果记录，未自行访问D57文件。没有实时检查AutoDL进程和用户电脑；从静态snapshot推实时资源状态不成立。

本笔记供主审合并，所有新建议均应使用独立版本、清楚标明计划数量，不改历史资格和失败分母。
