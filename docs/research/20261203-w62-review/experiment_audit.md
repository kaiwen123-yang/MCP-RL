# W62 A/B/E/F 独立实验复核

审查源：`/workspace/scratch/273b98a619d8/MCP-RL`，固定提交 `0d796efd9564fd4a23cf747a69b543e09e376116`。本笔记为主审查者的中间证据，未改仓库、未运行训练或物理仿真、未登录 D57。结果状态指提交快照；不能据此声称现场 H 迁移已结束。

文中 `W` 表示 `results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62`；`E` 表示 `W/learning/w62-e-b0-execution-v1/runs/93c793039076`。JSON 单行文件以字段路径作为精确定位，其他源另列行号。

## 1. 最需要修正的判断

1. **W62 的科学任务确已收敛到终局，已存在可以继续做研究的稳定运动基础。** 15 个 E 学习头均完整使用 8192 个真实闭合事件；修正后的原路线评价 136/136 通过，各头 A/B 独立完成 E30→E60→E300→E600。其含义是这些冻结身份在这些场景通过原运动资格，不是材料记忆收益已成立，也不是整个600秒一直在走。
2. **E 的 Mode0 现象不只存在于首批。** 全部90个 learned 冻结曲线（5法×3seed×3点×A/B）都只发出 Mode0，实际 guided swing 为0；90/90同时完成了往返任务。优化原任务与学会材料重访是不同目标。不能把采集122880事件等同于122880次有效机制探索。
3. **F 的 C0/48 有明确集合边界。** 每个训练材料的 B/recovered 各48条 query 无 C，三材料合计0/144；最终 heldout B/recovered 是40/48有 C，13/48达到原机制条件。故“B0绝不可能形成6–16s恢复间隔”“F最终C全未激活”均不成立。
4. **F simultaneous 有一个额外达标，但不足以证明联合学习优势。** 最终四臂为8、8、8、9/24。对 independent，均值cost降低0.41731，其中0.41667来自一条机制失败罚项消失；只有一条 paired discordance，3个学习seed成功数差为(+1,0,0)。这一条仅0.28923mm²相交，机械功和滑移并未在该例改善。
5. **恢复机制的面积门槛十分薄弱。** F最终B的13个通过中，7条相交面积<0.01mm²，9条<1mm²；中位数0.0016557mm²。应保留旧结果，并为W63另登记持续面积/有效加载/冲量指标，不能事后把W62成功删除或改分母。
6. **“NNLS0.47–3.19N全面赢低秩神经”只适用于旧0.76s短窗。** 最新6条16s固定控制轨迹、4材料同信息回放中，材料等权 conditioned soft RMSE为NNLS13.2356N、lowrank7.9914N、embedding7.9065N；但8ms前瞻误差仍分别51.65N、56.66N、56.31N。神经在同边界重建上更好，不等于前瞻控制世界模型已好用。
7. **算力已真实扩大，不应从旧AGENTS首批状态判断空转。** 最新容量回执实际峰27槽、测试目标30槽、吞吐认可22槽；曾有16个E采集器/8头同时增长。GPU的某内核43–48倍应与整条链吞吐、精确缓存、压缩/输出等分别报告。

## 2. E：完整训练、原路线、旧机制、reachable 是四类不同分母

### 2.1 逐头32个训练原件重算

读取 `E/<head>/train-*.json` 中480份 `status=updated` 原件，不以顶层summary代替。

| 头 | used | 配对batch | actor接受步 | critic更新 | 训练物理步 | E-exec额外响应物理步 |
|---|---:|---:|---:|---:|---:|---:|
| E-exec6201 | 8192 | 32 | 32 | 512 | 11444530 | 4906780 |
| E-exec6202 | 8192 | 32 | 32 | 512 | 11536150 | 4877960 |
| E-exec6203 | 8192 | 32 | 32 | 512 | 11512680 | 5006940 |
| E-Fisher6201 | 8192 | 32 | 32 | 512 | 11447480 | 0 |
| E-Fisher6202 | 8192 | 32 | 32 | 512 | 11561780 | 0 |
| E-Fisher6203 | 8192 | 32 | 32 | 512 | 11528590 | 0 |
| E-nominal6201 | 8192 | 32 | 32 | 512 | 11453290 | 0 |
| E-nominal6202 | 8192 | 32 | 32 | 512 | 11539930 | 0 |
| E-nominal6203 | 8192 | 32 | 32 | 512 | 11558820 | 0 |
| PPO6201 | 8192 | 32 | 347 | 512 | 11325610 | 0 |
| PPO6202 | 8192 | 32 | 247 | 512 | 11472600 | 0 |
| PPO6203 | 8192 | 32 | 377 | 512 | 11583350 | 0 |
| SPO6201 | 8192 | 32 | 512 | 512 | 11427250 | 0 |
| SPO6202 | 8192 | 32 | 512 | 512 | 11515410 | 0 |
| SPO6203 | 8192 | 32 | 512 | 512 | 11555840 | 0 |
| **合计** | **122880** | **480** | **2795** | **7680** | **172463310** | **14791680** |

requested=closed=used=122880，excluded=0，imagined=0；每头32个distinct batch event digest。事件数与5kHz物理子步数不能互换。训练物理合34492.662s，额外响应物理合2958.336s；响应分支不是新增actor/critic训练样本。每个学习头拥有自己的参数/优化器/随机状态，五种方法只有3个匹配学习seed，不是15个独立seed。

协议 `experiments/terrain_memory/w62/learning/e62-study.json:3–9,16–37` 冻结五法/三seed/8192/2048与4096与8192曲线、共同动作律/奖励/随机状态、局部响应采样。`scripts/w62/learning/update.py:151–180` 检查event_id不重复及采集动作概率复现；E-exec响应只在一选定状态、各合格模式一方向测量，不能称完整全局plant Jacobian。

### 2.2 各评价集必须分列

| 集合 | 原件/物理query数 | 结果 | 可支持的结论 |
|---|---:|---|---|
| 修正后 learned 原路线 | 15头×2case×4stage=120 | 120 passed | 各冻结身份自己的E30/E60/E300/E600资格 |
| 修正后未训练 controls 原路线 | 2对照×2case×4stage=16 | 16 passed | 两种动作对照本身已有稳定运动资格 |
| 旧原路线对照身份 | 12 | 8passed、4E300 task_criteria_unmet | 旧mission配置错误保留，不并入新136 |
| learned 旧12目标机制 | 15头×8窗=120 | 119完整机制不达标、1数值中断 | 身体往返稳定不能冒充12目标机制成功 |
| 未训练 controls 旧机制 | 16 | 16机制不达标 | 单列，不能充当15个学习头的样本 |
| learned 冻结曲线 | 5×3×3×2=90 | 90完成任务、0guided、全Mode0 | 模式探索未转化为贪心重访策略 |
| 未训练参考曲线 | 4 | 4完成；Fixed-B0两条3guided | 和learned分开 |
| reachable/同support三可见性 | 34support×3=102 | 全16s、全返家、0机制成功 | 该新版单格任务中的负结果 |

全部 native `*-physical.json` 为284份：148原路线（含12旧身份）+136旧机制（120learned+16controls）。物理共330056000子步，不能再把配套media receipt也计作新实验。

旧配置问题证据：`E/original-staged-route-registration.json` 明确4个旧对照E300发的是`single`任务，在约40s只完成1趟后站到300s，而原门槛要求5趟。修订登记在learned120原路线和learned120机制均尚未启动时完成；旧失败留档，新评估器`w62-e-r12-original-continuous-v2`重新逐级取得资格。

30个learned E600全通过，但第10趟完成时间为464.144–471.774s，随后稳定保持128.226–135.856s直到600s。这是正常注册的任务完成后资格观察段，不是600s持续行走，也不是靠提前单趟后静站通过。

learned旧机制119完整窗合1428个目标：252已达成、583无源、531有源无immediate pair、62有pair不匹配。四类正好和1428一致；119窗均完成23个身体traversal、回家稳定。另1窗是`spo-s6203 / A / recovered / U2`在71.2s的`WBC maximum iterations reached, original residual 4.96763`，计入120意向评价分母，不是完整12目标集合，不能删除，也不能叫跌倒。逐案原件 `E/final-evaluation/spo-s6203/w62-e-final-spo-s6203-v032-a-recovered-u2-physical.json`。

### 2.3 E模式坍缩与奖励/权限的具体关系

94份曲线原件的重算见`E_curve_recount.json`，90learned中每种方法/每个冻结点均6/6完成，issued_modes只含第一项，actual_guided_swings均0。Fixed-B0两条合243个Mode2、486个真实swings、3guided；Zero-actor两条合241个Mode0、482swings、0guided。只能从这里得出冻结贪心策略现象，不能断言训练期间完全没有Mode1/2。

实际奖励为 `scripts/s1_w59_learning.py:66–71`：

`5 Δlegal_progress - Δtime/60 - Δindentation/60 - 0.1 Δloaded_slip/60 - 0.01 Δold_cap + 10 Δlegal_laps - 10 physical_failure`。

没有显式source形成、恢复成熟、重访收益项。`learning/actions.py:13–19` 初始mode prior=[.64,.20,.16]，只有禁止连续hold的mask；Mode2并未被mask永久关闭。`session.py:81–83` 训练已有categorical随机采样+固定sigma Gaussian，`91–93`曲线贪心argmax。`update.py:64–148`不存在entropy bonus，只有PPO/SPO surrogate、KL回退，或Fisher/response约束。因此W63可对照熵/模式覆盖，但须说清已有随机探索，不能称“首次加入随机性”。Mode0先验最大、原任务奖励足够、目标机会稀少/实际commit丢失均与现象相容；需要消融才可分配因果责任。

首个E-exec开发统计 `E/initial-target-mode-exposure.json`：768事件（3seed×A/B×128）只有9个forecast机会、1次选择target、0实际guided。唯一6202/A Mode2在forecast时lateral偏移33.786mm、小于40.838mm可达界；实际commit时变41.554mm、大于40.834mm，指导被拒。`b0.py:29–35`是在实际落足基准上再次检查并clip，故不能把“选择了Mode2”算成“真正重访”。

另一个结构瓶颈：`experiments/.../motion/b0.json:5–10` hold仅50–100ms且不能连续，`motion/b0.py:70–94`落实此限制。现有动作无法直接表达保护同格6s的主动等待。单改奖励不创造这项控制权限。

### 2.4 reachable集合与原legacy集合不能互相替代

`E/reachable-evaluation/456c74e8c3e4/<head>/{A,B}.json` 共34个头-case（15learned+2controls，每头2case），每个6s真实support，三fork各16s。总support1020000子步、query8160000子步；71/102有源机会、3/102有pair、0match、102/102返家。三个pair均是Fixed-B0/B的三可见性重复物理，gap1.4836s；对recovered而言过短。

`learning/reachable.py:21–44`只改actor能看到的shared/private/reset因果cell历史，公共force-domain provider不改；`59–82`在每个实际输入同时读三种actor输出。`same_state_action_changes`统计“至少一个可见性输出与shared不同”的决策次数，并非独立试验、也不是有益变化。这里都没有成功，不能从微小动作差推断记忆无理论价值。

legacy使用旧12世界格（如U1[53,-6]）和长任务；reachable使用单格[60,-7]的16sshuttle。两者机制/窗口/源分布不同。原B0的其他场景确实有6s以上FR→RR恢复间隔，见下节。

## 3. B/C 与 F：是否真正形成了可用的材料历史

### 3.1 已运行60个B/C独立物理窗口

`W/motion/observations/*.json`共60条独立original路径，support1800000子步（360s），query4800000子步（960s）；每条16squery均完成并返家，10原注册task_complete、50task_unmet。它们包括开发、不同motion方法、可见性、C求解方法、预算和材料因素，不能把60当同一方法的随机重复。

同一物理窗口的short/recovered重评分不增加物理样本。57条保留完整paired score的回执中short匹配10、recovered匹配10；三条`paired_scores_same_physical_window`为空（hybrid B shared/private、mppi_mean B shared），本审计保留缺失；`component-interactions`对shared B另引用raw result，明确source=0、pair=0。详细60条保存在`B_C_motion_recount.json`。

反例直接否定“固定B0永远只有1.2s”：`motion/observations/w62-b0-dev-v1-B.json`源7.4636s、release7.4670s、RR14.4468s，gap6.9798s、相交147.4965mm²，recovered同窗评分为1。A原例gap1.2638s、181.4507mm²，short匹配。原B例按short任务状态task_unmet正确，不能据其short状态否定它的recovered机会。

### 3.2 F完成的是12头、144对、288真实训练query

`experiments/.../joint/f16-v4.json:3–34,37–51,63–89`：四方式×3outer seed(6281/2/3)×12pairs=144pairs，288次16squery；8个heldout材料×12头=96final；simultaneous三头×8材料×4swaps=96factorial。每对共用一个6s物理support的COW snapshot，但plus/minus分别真正积分，不是离线扰动分数；二分支在一个租用槽下顺序执行。保持matched真实query预算，A/C块实际更新数并不相等。

| v4阶段 | support数 | query数 | support子步 | query子步 | 完整/返家 | 原机制成功 |
|---|---:|---:|---:|---:|---|---:|
| development | 4 | 8 | 120000 | 640000 | 8/8 | 2 |
| train | 144 | 288 | 4320000 | 23040000 | 288/288 | 84 |
| final | 96 | 96 | 2880000 | 7680000 | 96/96 | 33 |
| factorial | 24 | 96 | 720000 | 7680000 | 96/96 | 34 |

v4共268份outcome、488query、8040000support子步。顶层F support8160000包含v2两次有6s support但query未启动的开发中断60000子步，以及v3两support60000；顶层12development query=8v4+4v3。v1/v2/v3均未开放正式训练；不可把这些开发负例遗漏，也不可充当v4正式训练重复。v1两初始化失败无索引可记录物理。`index.json`字段`F_eligibility`、`F_actual_physical_runs`和v3两独立outcome可相互核对。

实际更新：independent/A_then_C/alternating各36pairs，A更新18、C更新9、非零改变pairs27；simultaneous36pairs，A36、C36、非零改变36。共A90、C63、117个非零pairs。45个非零pairs两query的physical_cost完全相等且C两边都无暴露，joint差只来自calibration；其中simultaneous18pairs仍会同时改C，是两点随机梯度估计把A侧校准差投影到C方向的噪声，不是C对物理收益的证据。`joint/campaign.py:137–147`给出精确objective和更新公式。

### 3.3 C激活0/48的完整集合图

| 集合 | A/short query | A中C暴露 | A成功 | B/recovered query | B中C暴露 | B成功 |
|---|---:|---:|---:|---:|---:|---:|
| v4开发 | 4 | 2 | 2 | 4 | 0 | 0 |
| v4训练 | 144 | 144 | 84 | 144 | 0 | 0 |
| v4final | 48 | 48 | 20 | 48 | 40 | 13 |
| v4factorial | 48 | 48 | 18 | 48 | 40 | 16 |

开发fixed_B0不启用C；开发A的fixed_AC都启用了C但都失去原目标，2个开发成功来自fixed_B0。训练B三材料6272011/12/13各48query，立即FR→RR的gap分别1.1668、1.2104、1.2054s，均过早；所以0/48×3，不是0/48代表所有F。训练A三个材料的成功分别48/48、36/48、0/48；6272013的已有pair gap约6.41–6.66s，反过来不适合short。

原因在`joint/revisit.py:18–39`。目标key固定[60,-7]；只有因果observer仍记录last_owner=FR、已卸载、源来自query、且释放后已进入指定gap，才永久arm C。arm之前始终执行固定B0 acquisition，候选数0。若RR提前接管世界格，FR资格先消失，C没有权限阻止此次抢先落足或主动等待。heldout材料改变落足/接触时序，40/48 B能保持到成熟，因此C激活；这不证明训练学会了恢复，它主要是未见材料中天然机会分布变了。final唯一没有C的B组合是6272034在seed6281/6283，共2seed×4arm=8条，gap1.1294s。

`F_final_96.csv`逐query列出了四臂×3seed×8材料的case、间隔、C次数、success、成本、raw路径；`F_query_rows.json`还包括video SHA、PTS和完整元信息。不要将CSV中的all_pair_gaps都叫匹配gap，它还含不合格的pair。

### 3.4 联合优势的分解与统计边界

| final方法（各24query） | 机制成功 | joint cost均值 | 去机制10分罚项的cost | work J均值 | slip m均值 | force tracking MAE N |
|---|---:|---:|---:|---:|---:|---:|
| independent | 8 | 6.860358759 | .193692092 | 276.260674 | .123763655 | 1.869591 |
| A_then_C | 8 | 6.860055305 | .193388638 | 275.901105 | .123599314 | 1.861664 |
| alternating | 8 | 6.860617635 | .193950968 | 276.523661 | .123871353 | 1.863342 |
| simultaneous | 9 | 6.443045125 | .193045125 | 274.766865 | .122929255 | 1.861129 |

cost定义不是“纯机械代价”：`joint/campaign.py:36–43`为1000×不完整+100×未返家+10×无匹配+路线残差平方+0.1work/400+0.1slip/.5+0.1peakFz/200+0.05(calRMSE/40)²。所有final均完整返家，因此这里前两罚项均0。

simultaneous相对independent的平均cost差−0.417313634，其中一条额外通过带来的−10/24=−0.416666667；去这一机制罚项后均值差只有−0.000646967。三seed各8材料成功为independent(3,1,4)、joint(4,1,4)；cost差分别−1.250344691、+.001773364、−.003369575。只有一个paired discordant，探索性精确双侧discordant检验p=1。数据不足支持稳定优势；也不能反过来说“joint完全没有变化”。不同方法在同材料/初态配对，学习seed只有3，材料只有8；288训练query、96final、5kHzticks不能当独立大样本制造显著性。

额外通过的准确身份：seed6281、index5、material6272036、B/recovered。independent gap6.9568s、overlap0；joint gap6.9546s、overlap0.289229964mm²。两边support digest完全相同、C39次，实际query独立积分。independent→joint在该例work256.276→259.036J，slip.114821→.116611m，tracking1.664394→1.675685N，home误差.020500→.023388m，progress完全一样1.140223m。因此这例改善的是注册的几何二值门槛，不是这些机械指标。

factorial各24：A0C0=8、A1C0=8、A0C1=9、A1C1=9成功。A0/C0是同seed初始化参数，不是已经训练的independent头（`campaign.py:112,132`）。相应平均cost6.859245576、6.859286262、6.443422447、6.443045125；其中C1侧多出的达标发生在seed6281/index6/material6272037/A，四格依次为false、false、true、true，没有清晰A×C协同证据。**这与joint-vs-independent的唯一discordant（index5/material6272036/B）是两个不同案例；后者factorial四格均成功，不能用前者替后者归因。** A1C1与相同final使用同冻结参数/同scene RNG再做真实query，算真实物理成本但不是更多独立材料。

### 3.5 极小面积、持续性与足印来源

按96final的video event ledger重算（并用case的原gap门槛判断）：59query有FR→release→immediate RR pair，33匹配，与outcome.success完全一致。A的20成功面积34.5966–280.4530mm²，中位139.2377；B的13成功面积0.0000396338–33.3400mm²，中位0.001655735。B内7/13<0.01mm²、9/13<1mm²。最小者A_then_C/6281/final01，material6272032；同材料seed6281/6283的8条成功中7条极小，另一joint6281约.18606mm²。

源事件时标到release：B13成功仅2.6–3.2ms；A20为4.4–393.4ms。这是该cell最近source event的span，不能未经原始接触/力时序复核就等同整次支撑持续时间。紧凑outcome/video没有源力/冲量字段，本审计没有编造源力。主审查者正在取代表raw result/5kHz日志。

`motion/history.py:24–51`仅取目标首次reload位置，与source开始/释放两个足印分别交集，再取max，要求`>0`；没有持续面积积分、没有最小面积、没有最小有效加载/冲量门槛。它严格遵守W62合同，不能现在改判。但作为“材料足够受载、卸载恢复、被另一腿有效利用”的证据强度很弱。W63应记录源足印全时序union、persistent intersection/面积时间积分及源/目标加载冲量；门槛只能先在development按测量精度/物理量级注册，所有旧评分和新评分并列，失败全留。

## 4. A：短窗经典强基线与长历史世界模型分别回答什么

### 4.1 用户给出的NNLS范围是真的，但窗口不是最新16s

`W/material/robot-force-comparison.json`18条（3旧W61固定控制材料612241/2/3×6方法）每方法相同30fit帧=.24s，15cal=.12s，95query=.76s，8ms观测，query有190soft foot samples。NNLS各材料2.6548、3.1935、.4748N；lowrank20.3238、5.4787、10.4413N。这里确实NNLS明显赢。`robot_compare.py:26–29,73–100`明确同测量采样/相同fit/cal/query masks，未把query force泄露到fit。

但它是0新物理的既有固定控制短序列，cross_history_rows=0；NNLS为7个自由非负谱系数，神经适配为3latent、旧family权重6111和两次GN。相同物理数据不等于相同参数自由度或相同CPU成本，NNLS也不是读取真值参数。可作为强系统辨识基线，不能用于判决跨腿长历史方法全部失败。

### 4.2 最新6条16s回放的独立复算

`experiments/.../material/a1-revisit.json:69–75`冻结：F开发材料6272021/22各Ashort/Brecovered共4窗口，另独立B材料6272401/A、6272402/B共2窗口；同6s support、16squery、750/2000观测帧。仍只用首次soft加载后30帧fit、接着15帧cal；剩余support推进状态但不再拟合，query不更新参数。36主模型回放+12world private/reset=48次计算，复用480000query/180000support物理子步，新增物理和训练均0。

独立脚本从每窗RMSE平方，先材料内条件等权再四材料等权取平方根，逐项assert与汇总一致：

| 方法 | conditioned soft RMSE N | bearing RMSE N | 前瞻8ms bearing RMSE N | 零牵引残余高度RMSE mm |
|---|---:|---:|---:|---:|
| frozen PANN | 14.2806 | 17.9810 | 53.6129 | .004417 |
| ordinary KV | 23.1329 | 28.0302 | 57.7719 | 无 |
| spectrum NNLS | 13.2356 | 16.6664 | 51.6548 | .018402 |
| embedding | 7.9065 | 9.9551 | 56.3083 | .007507 |
| conditional lowrank | 7.9914 | 10.0637 | 56.6568 | .006770 |
| world response shared | 8.0535 | 10.1418 | 56.4517 | .006907 |
| world response private | 7.8868 | 9.9305 | 56.6409 | .033149 |
| world response reset | 45.3135 | 56.1098 | 81.6075 | .033261 |

NNLS/lowrank逐窗soft RMSE为15.3256/9.1116、.5880/7.6947、9.4011/4.1673、3.3606/4.5045、18.9245/10.0599、13.2342/8.0191。材料/任务相互作用明显，不应挑一个窗口代表总体。conditioned使用当前实测sole boundary，是重建任务；prospective必须预测未来，所有误差仍大。不能把conditioned重建收益写成已经解决MPC前瞻预测。

置信带也不能拿各模型自身宽度直接排名。`registered-reload-basis.json`给出所有方法每窗同一error radius比较，四材料等权coverage：PANN.6909、KV.4532、NNLS.7094、embedding.8660、lowrank.8570、world.8619、private.8631、reset.1225。各自校准带覆盖中NNLS仅.2784、PANN.9252，很大部分受band宽度不同影响。normal-force cap coverage虽然全1，平均headroom约987–1282N，过宽不能当作实用安全保证。

world shared/private的force差小且方向混合，但共享的free-surface residual明显优于private（.0069 vs .0331mm），reset整体force大幅恶化；因此“记忆全无作用”也不正确。它尚未转化成同预算稳定闭环收益，尤其shared相对private。

### 4.3 闭环权限与A职责

生产2ms X force-domain provider仍冻结，A新谱主要进入planner-visible belief。`registered-revisit.json:9788–10144`引用实际A×C 2×2：CPU-QP下adapted/frozen对结果完全相同；hybrid下A适配使A案work−6.25J但slip+.00522m、peak+18.04N、tracking变差，B案work−1.45J但slip+.00378m、tracking变差；A/B目标match均未改善。每格只有一个固定case路径，不是跨seed结论。

因此建议W63保留NNLS为强基线；区分“可识别参数/恢复状态估计”“校准的不确定性”“未来接触/力预测”“闭环实际收益”四个任务。神经方法可以承担跨材料先验、状态/不确定性、可微快速代理，但不能仅因希望有新算法而淘汰经典方法，也不能在未验证前把神经预测直接替代X约束提供器。

## 5. 资源结论：可以并行多研究线，但不是越多物理worker越优

`AGENTS.md:9–13`规定专用卡、动态pool、E优先10采集器和M1版本边界；其首段15头首256状态是历史入口，最新状态看独立回执。`W/operations/dedicated-capacity.json:55–57`最新实际峰27、测试目标30、accepted22。

有效物理时钟采样窗口16/18/20/22槽的aggregate physical_s/wall_s为.624886/.645729/.724905/.784598；对应有效墙钟115.221/248.569/220.719/150.396s，clock coverage约.983/.982/.995/.985，CPU观察约19.42/19.30/21.09/22.74核。工作组合不同、时段非完全连续，不能把这四点写成严格控制的可扩展性曲线。认可22只对当时混合负载和预算有效，30测试目标不是30槽被证明最优。

实际采样证据：`operations/dedicated-physics/E-collectors-10.json`10采集器/5头25.608s关闭44事件=103.09/min，12采集器/6头25.610s55事件=128.86/min；`E-sampling-target-10.json`另25.393s只27事件=63.80/min，说明单窗口会随队列/版本阶段变化。后来的`operations/formal-gpu-material/live-sampling-width.json:1–8`16采集器/8头35.3701s关闭96事件（162.85/min），每路有PID/同版本物理时钟增长。不能把10理解为最大已用并发。

GPU：专用capacity的observer同packet GPU路径包括打包/拷贝/计算/CPU修正，2–26streams测得CPU/GPU速度比仅.264–.391，尽管force误差<约1.27e−10且mask一致；此处GPU并未加速。另有大批GPU QP/材料压缩等收益必须按自己的运算边界报告；GPU99.5%观察窗口不自动证明端到端simulation快。生产M1精确FP64缓存按每头版本接入，记录真实库hash/PID/命中；这些可以改善吞吐而保持科学定义，但不能从算法小核倍数外推全流程。

建议W63六研发线是六个任务队列/负责人，共享同一pool。E采集以一头A/B原子两槽，单评价一槽，重计算/材料worker按实际CPU和RAM claim；视频与压缩/交付和物理按真实资源解耦。目标是每墙钟得到更多有鉴别力的闭合实验，不是多造同质失败或填满96GB。没有墙钟结束时限，不因聊天结束kill；H继续按独立已授权工作处理，审查不擅自改它。源快照settled、W62 active0/waiting0，而H未全部完成，`can_finish_project_publisher=false`。

## 6. W63建议：先建立机制权限和信息对照，再扩学习预算

### 6.1 动态worldcell必须是预注册因果选址算法

当前 `FootprintB0.__init__` 固定key→xy（b0.py59–60），F另用固定key查询M1（revisit.py18–30），评分器又固定同key（history.py5–21）。W63不能只改一个索引；需统一`target_id/key/source_event_id/source_footprint_region`发布、观测、动作解析与审计接口。

可实行的状态机为：观察源足受载→登记其真实世界足印union和足够加载证据→冻结目标ID/区域→卸载保护→主动等待/绕行至成熟→目标腿reload→观测材料与任务收益。只能读已发生的足位/法向力/测量历史，plant真值只给离线评分。选址规则须在训练前冻结，不能成功后挑“刚好踩中的格”。所有原始源机会、未选、被拒/遮挡/越域、提前被其它腿覆盖、窗口耗尽均保留，不能在新任务中消掉困难分母。

动态足印和固定[60,-7]应是两套明确评估身份；保留旧任务作为回归/对照，新任务每臂相同选址与动作权限。增加连续面积/有效加载的科学指标，不凭当前F极小面积结果临时追溯阈值。新阈值应在development基于采样精度和力学量级确定，冻结后所有holdout保持不变。

### 6.2 主动等待要在C成熟之前可控

当前F未成熟时固定B0，C无法保护源格；当前hold50–100ms且禁止连续不足以形成6s等待。W63应提供受支撑约束的可累计等待/步频/避开源区域行动，在实际足落边界commit。必须同时计入时间、偏航、能量、滑移、失稳、路线未完成代价，保持预注册总物理窗口，不能无限等到成功。

最有区分力的首组矩阵可以冻结：目标规则fixed/dynamic×acquisition常规/保护等待×visibility shared/private/reset，再用固定稳定X和同A强基线跑相同开发/heldout场景。并行处理B可达性、A估计、C候选执行、D动力学、E奖励/探索、F联合，不应让六线都重新训练大网而缺机制暴露。

漏斗建议逐层披露：source机会→目标选中→nominal可达→实际commit→非零有效面积→卸载→保持历史到成熟→C暴露→immediate合法reload→连续加载成立→历史改变行动→闭环收益。每一层给固定分母，记录drop原因；渲染视频和5kHz日志按关键事件对齐。

### 6.3 E奖励/探索与F外循环的最小科学对照

E可比较原reward、预注册potential-based历史任务塑形、同reward加模式熵/可行机会探索三个因素，但已有categorical/Gaussian随机性必须作为基线。探索必须发生在可执行、目标即将可达的决策状态，并衡量实际guided，不能只提高Mode2概率。保留原路线/成本作为外部评分，不能靠塑形分数宣布目标完成。

F先确认训练材料每个目标间隔都有真实可用的C前/后暴露，不必要求开发算法“必须显著胜出”才开放研究；应要求机制可测、信息路径正确、失败定义完备。新的黑箱更新可对未激活块做预注册mask/条件梯度或校准控制变量，避免A-only校准差误推动C；四臂继续匹配真实query、support、候选预算和heldout，分别披露块更新次数。不能在某臂失败后换材料/延长窗口追成功。

joint统计用3seed配对和材料聚类，报告每seed、每材料、每case完整表及不确定性。冻结旧任务回归和新机制任务后，允许负结果自然结束；不要求“必须显著”，但也不以微小二值擦边通过包装稳健优势。

## 7. 复算文件、已读范围与未覆盖

可重现脚本：`audit_w62/recount_experiments.py`、`audit_w62/recount_additional.py`，均仅用Python标准库读JSON，不导入项目仿真模块。主输出 `experiment_counts.json`、`E_curve_recount.json`、`E_reachable_rows.json`、`A_recount.json`、`B_C_motion_recount.json`、`F_query_rows.json`、`F_final_96.csv`、`F_final_area_recount.json`、`F_final_breakdown.json`、`F_final_paired.json`。

结构化已读清单 `read_manifest_experiments.json` 与 `read_manifest_additional.json`，包括480训练原件、284native physical、94curve、34reachable、268v4outcome、60motion、A两新版数据及F复合细表。另人工读了最新AGENTS入口、w62index选择字段、对应E/F/A/motion协议、F v3两outcome、资源容量/采样/缓存/压缩回执、daily相关段和上述代码；每份JSON完整解析不等于人工逐字阅读大数组。

明确未覆盖：没有逐字审阅整个git全部历史；没有下载/读取1.52TB Release每字节；本子任务没有重新播放全部视频，没有现场D57进程复核，没有重算所有原始5kHz数值数组，没有全部F源力/冲量。代表视频/原始日志由主审查任务并行核对，X/D/GPU核心控制证明由代码审计分工。紧凑原件中missing的配对字段保留missing；统计和可验证事实尽量从独立receipt重算。最终对用户不得称“全仓所有字节和全部原件已经读完”。
