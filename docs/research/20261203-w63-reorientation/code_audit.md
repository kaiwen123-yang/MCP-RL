# W63纠偏：调度暂停语义与控制性能只读审计

审计源码 HEAD：`c2043b25620a3bb80e28cfa2bc8f9f4a1cecd2d5`。审查日期2026-12-03。只读仓库、已有索引和源码，没有访问D57现场、发hold、启动任务、修改仓库或杀进程。SSH配置权限错误没有被修复或绕过。下文为后续实施建议，不是已经生效的操作回执。

## 1. 当前调度器的hold其实是永久标记superseded

来源：`scripts/w63/schedule.py:16–18,108–140`。

实际读取文件为 `ROOT/work/w63/held-sources.json`。现有D57回执的根树是 `/root/autodl-tmp/MCP-RL-w63`，所以预期物理文件为 `/root/autodl-tmp/MCP-RL-w63/work/w63/held-sources.json`；现场仍应以调度PID的入口文件、cwd和解析后的路径核对。冻结runtime的 `work/w63` 是共享根目录的符号链接（`schedule.py:38–48`）。

当前有效schema只有：

```json
{"held": [{"prefix": "某调度ID前缀", "source": "某源码SHA前缀", "reason": "说明"}]}
```

没有可恢复 `paused` 状态，没有 `mode`、`enabled`、到期时间或resume语义。`reason`仅为记录信息。`paused(n,r)`执行`n.startswith(prefix) && source_commit.startswith(source)`，随后对于尚无state的票据直接写：

```text
state = unrun_predecessor
blocked_by = [superseded_before_dispatch]
```

这个state属于terminal。撤掉hold不会恢复：主循环首先`if n in state: continue`，waiting也要求`n not in state`。其有依赖的后继还可能继续被标记`unrun_predecessor`。因此把用户要求的“暂停新的正式派发”直接翻译为现有held规则会改变科研票据生命周期；不能将其描述为可恢复暂停。

### 1.1 当前E3/F3的精确身份

仓库`.../w63/index.json`采样时间为 **2026-12-03 14:17:32 +08:00**，并非当前D57实时读数。它给出：

- generation：`source-stance-v3`；
- 正式运行source：`dda7a1ee99f732d988dc837c58c171fa5d478d18`；
- registration SHA-256：`18c8ab098f6a17080ba42d59db4ef3bc86fda847944f1df2bc49bc7664d808e7`；
- 首次开放：2026-12-03 11:58:37 +08:00。

**不能用最新main的c2043作为这些正式票据的匹配source。** 本次clone没有dda7旧commit对象，未将当前树与旧运行树逐文件比对；引用运行source来自发布索引/dispatch回执。

调度器ID是`E3-...`、`F3-...`，不带`w63-`；资源租约ID才是`w63-E3-...`、`w63-F3-...`。渲染是`video-E3-...`、`video-F3-...`，不应随正式训练暂停，D2/P2也不应匹配。旧D的hold如`d-queue-`+`fbe93c6c`只针对旧失败源码，不等于D2暂停。

源码确认：`ef_generation.py:13–16`映射逻辑E/F→物理E3/F3；`ef3_campaign.py:39–57`构造正式票据、gate与独立video；`60–65,93–109`检查source和registration精确绑定；`ef3_registration.py:211–227`保持既有dispatch身份。

### 1.2 running与submitted必须区分

`schedule.py:120–121`对所有已有state直接跳过hold，因此submitted也受保护。submitted表示已经启动lease wrapper，不代表已经拿到物理槽。`scripts/w61/lease.py:624–627,708–733`先写waiting，每12秒尝试claim，拿到槽后才Popen实际worker、写running。

因此：

- 当前hold不会杀running；
- 当前hold也不能阻止已经submitted、仍waiting的wrapper未来取得物理槽；
- 将其称为“从此不再开始任何E3/F3物理”没有代码依据。

14:17快照有5个E3/F3唯一job占6个槽：E-Fisher一对槽，加F的alternating6381-05、simultaneous6381-04、independent6382-04、simultaneous6382-01。另有PPO6301-02和A_then_C6381-07已触发的command但未出现在该快照占槽列表；不能仅凭这一静态差集断定它们现在是waiting、刚结束或仍running，需读原lease和PID/物理时钟。

`journal.py:25`主动跳过submitted，所以`index.jobs`只列结算项，不能用“index.jobs里没有这个job”宣称未派发。应同时看`actual_commands`、`resource.shared_locked_slots`和现场租约。

## 2. 当前授权范围下的最小停止新派发方案

### 2.1 沿用旧held，明确未发E3/F3不再复用

根代理进一步明确本次操作意图：停止所有版本E3/F3的新派发，保护全部submitted；旧unissued正式票据不恢复复用，后继改正后新身份另过科学门。在这一明确语义下，**可以沿用现有held消费器，无须本轮增建或热换调度器**。

仅合并两条`prefix='E3-'`和`prefix='F3-'`、`source=''`到现有held数组。空source在本代码下有意表示匹配该严格前缀的所有版本，并非遗漏；可另记`observed_source='dda7a1ee99f732d988dc837c58c171fa5d478d18'`、用户指令ID、停止新派发而保护submitted的语义。这些附加字段不改变调度行为。严格前缀不能为空或扩成E/F，也不能加租约层的w63-前缀。当前方案不匹配D/P2或video-E3/F3。

保留原有D/B held，原子read-modify-write，并记录应用前/后文件摘要；若期间其他writer改变原文件，则重新读取合并，不能用旧副本覆盖。这里必须称为“未发E3/F3被superseded”，不能声称可按原票恢复的暂停。原分母和已完成/失败/运行回执保留。

如果以后需要可恢复pause，必须另建非终结admission语义；当前代码没有这项能力，不能只添加一个未被读取的mode字段假装实现。本次不要求建设此新功能。

若用户明确要求连已经submitted但尚未拿槽的wrapper也不再启动物理，需要另定义`pause_new_physical_admission`。这应由lease admission中的协作检查实现：等待时不持物理槽，记录paused，恢复后继续，已running不再重查导致中断。当前已存活的旧wrapper不会因修改磁盘源码自动加载新检查，因此不能声称只推一份配置就能立即做到；部署和迁移需由现场明确区分waiting wrapper与物理worker，不能笼统杀PID。

### 2.2 现有消费器的竞态不能靠原子写文件消除

当前每轮只在108–109读取hold一次，然后构建waiting并在158–176连续Popen。政策若在这期间变更，已构建的waiting仍可继续派发；原文件atomic rename只防半写JSON，不防这个竞态。

本轮不改调度器时，需接受并精确记录这个边界：在文件写入之前读入的waiting批次可能继续派发多个job，不是保证最多一个；数量受该轮可用余量和回填逻辑决定。分别记录请求文件写入时刻、第一次看到匹配票据的新superseded回执时刻、二者之间新增submitted清单；保护这些已发票据，不回溯杀进程。不能把file rename时间直接宣称为严格零新派发时刻。

若后续要保证线性化准入，才需一个由policy writer与最终Popen检查共用的短锁；当前`scheduler.lock`整个run生命周期持有（78–79），不能拿它直接让writer等待。此为将来的实现建议，不是本次必需改造。

`register --repin-unissued`（51–73）也存在检查state后到manifest写入期间的竞态，且不共享调度锁。本次停止操作不需要repin；旧state的source、PID与immutable runtime不变。以后修复这一功能时，state检查与manifest替换需使用同一短准入临界区。

需要保留的现场回执：selected-unissued、protected-submitted-waiting、protected-running、unaffected-D/P2/media；每项完整ID/source/runtime/PID起始标识、policy digest和应用时间。PID存在本身不是充分身份检查，至少核对cmdline/runtime和进程起始时间，防止PID复用。

这不是建议给整个共享池降容量到0，也不是建议改EF3的冻结registration或dispatch SHA；那些做法会影响D/P2或把等待者变成技术失败。

## 3. GitHub发布不能冒充D57已经应用

`.gitignore:2`忽略`work/`，`git ls-files work/w63/held-sources.json`为空。调度器没有pull/fetch或读取远程控制指令的逻辑。

`scripts/w63/journal.py:14,199–218`的fetch/rebase发生在`WORK/journal-tree`，作用是将最新远程文档与本地索引/日记整合后发布GitHub。它不会把GitHub新配置复制回科学根树的`work/w63`，也不会令已运行Python调度器重新导入源码。

所以当D57连接不可用时，可以发布具体可审的修复与操作说明，但必须分别报告：

1. GitHub已有待应用策略/补丁；
2. D57现场未核到应用回执；
3. 未确认新E3/F3准入已经停止。

若后续建立GitHub→D57控制消费器，应限定固定repo/path/schema/完整commit与被授权动作，写本地policy和应用回执；当前仓库不存在这条消费链，不能虚构。

## 4. WBC、MPC和记录热路径的源码事实

| 热点 | 源码定位 | 已确认事实 / 未确认边界 |
|---|---|---|
| WBC等式消元 | `w62_reduced.py:13–25` | 每tick对E完整dense SVD，再构造origin/N；不是只在模式变化时算 |
| 重复线性代数 | `w62_reduced.py:21,36,60` | `N.T@P@N`计算两次；末尾`lstsq(E.T,-grad)`再做一次最小二乘分解 |
| WBC求解器 | `w62_reduced.py:35–50` | 每ticknew OSQP+setup；仅通过ambient primal/语义dual手工warm start |
| MPC求解器 | `w62_common.py:106–125`→`s1_w54_f_r52_backend.py:439–448` | 每次replan new OSQP+setup；约20ms逻辑replan，不是2ms每tick都MPC |
| 载荷分配 | `w62_common.py:20–56` | 先lstsq；原分配可行则直接用，仅需要受约束修正时再new OSQP |
| 材料域 | `w62_common.py:75–104`; `w62_material_force.py:21–31,39–52,69,76–86` | 每当前发布重建FootForce，clone世界状态；forward已有每FootForce的delta缓存，horizon已有本次几何memo |
| D队列预测 | `w63/cd_control.py:61–80,101–124` | 激活延迟预测时额外10个MuJoCo子步，并再算预测状态model quantities；不是只一次线性外推 |
| 500Hz日志 | `s1_w54_f_r52_backend.py:736–762,777–789` | 每tick构造多字段数组记录，每500行同步转换和压缩NPZ，再重写manifest |
| horizon日志 | `w62_common.py:133–148` | 每50次replan同步压缩horizon rows |
| 事件/派生日志 | `s1_w54_f_r52_backend.py:259`; `w63/cd_control.py:37–44`; `w63/ef_backend.py:66–72` | 事件开文件append，端口记录与越来越长的option/event JSON在flush中写出 |

这里只确认源码存在的代价，没有在当前现场做profile，不能据此宣布SVD一定占最大比重，或承诺具体倍数。已有WBC transform/setup/solve/map与record_serialization_io计时应先利用，再补wall/CPU/bytes/tail分解。

## 5. 保持物理约束一致的性能改造顺序

### 5.1 最小代数去重，先于跨tick缓存

- `whiten=False`时直接复用本tick已经计算的`curvature=N.T@P@N`，不再重复乘法。
- 若rank/rcond定义保持相同，利用本tickSVD求等式dual：`y_eq = U_r diag(1/s_r) V_r.T (-grad)`，不再另调一次`lstsq(E.T,-grad)`。仍在原坐标检查stationarity和每类primal残差，数值舍入变化也记录。
- 预分配固定shape的数组与CSC index映射，避免每tick重复Python列表/稀疏结构转换；不能把变化数值留成旧值。

### 5.2 复用求解器结构，不能复用已过时的数值模型

为WBC/MPC/allocation各自保留solver workspace，结构signature至少包括变量/行语义、equality与moving-row集合、rank、CSC pattern、设置及接口身份。相同pattern通过OSQP update更新q/l/u和P/A数值；模式或rank变化时按新结构重建。

**接触模式不变远远不够缓存N或数值分解。** 浮基动力学行含当前M/J，姿态和接触点改变时E也变；forcecap、权重、h及边界同样改变。缓存旧N会破坏E N=0与E origin=b；缓存旧P/A factor会解另一个QP。数值P/A变化仍需要相应数值更新/重分解，能省的是setup、symbolic pattern与分配等开销，不能承诺完全零分解。

OSQP官方接口允许在不改变CSC稀疏pattern时更新P/A数值及q/l/u，并保留warm start：https://osqp.org/docs/interfaces/python.html （需以本项目冻结1.0.5版本实际接口核对；不顺带升级版本）。

旧SVD基在连续tick间可能符号翻转/旋转；继续用ambient primal和物理行dual映射，不能直接将旧reduced向量当新坐标。保留原4000预算/容差/物理硬界，独立报告setup/update/solve/polish与总时间。

### 5.3 进一步可考虑结构化浮基消元，需新身份验证

原最常见等式仅有6个浮基动力学与非活动脚零力。可以用新的精确代数实现：移除inactive force变量；以关节加速度和active force为自由变量，每tick重算当前6×6 `M_bb` 分解，并由

`qdd_base = solve(M_bb, -h_base - M_bj*qdd_joint + J_base.T*force)`

形成当前affine map，再精确变换P/q/A/l/u。这样不需要对全E每tick做通用SVD；它不是复用旧状态，也不是忽略浮基动力学。若出现额外等式、rank异常或预设结构不符，走明确fallback到当前通用消元。

此自由基通常非正交，warm start不能再用`N.T(x-origin)`公式，而应使用对应自由物理变量或正确左逆。仍须核原行、目标与KKT；不能把“相同物理约束”自动等同“相同数值收敛/轨迹”。它是后续候选，不是已完成的加速。

### 5.4 精确材料缓存与记录异步化

材料缓存仅能在相同publication/model version、state内容、footprint ownership/面积、dt和delta下复用。当前foot对象内forward memo与horizon几何memo已做，不能当作新工作。不能仅凭同一cell ID或接触模式跨发布复用：e/q及边界都可能变。

记录可使用预分配块与有界写出队列，将压缩/manifest提交移出控制计算。原500Hz/5kHz数据、时间戳、字段与失败最后一块必须完整保留；队列饱和应记录可见backpressure或自然实验失败，不能丢行、降低采样率或伪造时钟。仿真可等待I/O而不改物理dt，实机延迟要另外计入。完成回执只在所有块写完、size/digest核对后发出，不能让上传器读取半文件。

特有风险：当前存在live `os.fork()` 分支（`w63/ab_physics.py:272–285`）和pickle snapshot（`s1_w59_snapshots.py:15–16,30–32,56–60`）。persistent OSQP/native handles、后台logger线程/锁不能被无审查地序列化或继承。保留可重建的matrix/semantic warm primal-dual状态，分支内重建workspace；异步logger需明确fork前flush/after-fork重连，防止死锁和跨分支写同文件。既有D已因派生native对象保存出错，并在`cd_qualify.py:63–66`专门排除`nominal_plant/pred`，不应重犯。

## 6. 最少且有意义的验证，不泛化smoke

用户新的明确指令允许真实人工标注轨迹的事件回归；其优先级高于AGENTS历史章节对无信息mock/shape/import/smoke的限制。这一授权不应被旧措辞阻止。

建议仅围绕真实改动验证：

1. **事件定义**：使用用户/人工标注的真实轨迹时段，核首次卸载、连续离地、格级/足级载荷、重新加载的各自时间；保留人标置信度和分歧。它不产生新机器人样本。
2. **调度控制**：以保存的真实manifest/state/lease快照做选择表回归，验证完整source与ID匹配、D/P2/media不受影响、running无状态变化、pause解除后恢复eligible。并发验证只针对“policy改写与最后Popen之间”的实际race，使用捕获的真实票据，不运行物理。
3. **数学等价**：选接触切换前后、soft cap变化、触地/失稳前的原保存QP序列，比较原行残差、KKT、目标、tau/command；不是只复算已证过的7矩阵哈希。
4. **性能**：同一序列同数值精度测setup/update/solve/record总p50/p95/p99与峰值；再对通过者开新身份的必要闭环门，不能拿离线QP等价直接借旧E600。

没有必要为这个纠偏重跑整个W62、所有已完成资格或新增通用全仓单测。D/P2的既有running继续按原身份自然闭合，新性能实现不热换其控制器。

## 7. journal.py最小改动：只对未来新自动块按日upsert

本次只建议改`describe:156–186`和`commit_record:188–218`，不新建日志体系，不改物理、调度或Release publisher。当前按内容hash生成event（159–160），每个新hash又被205–208追加一整套累计段，造成同日重复增长。

1. `describe`用稳定事件ID `YYYYMMDD/w63/daily-auto-v1`；标题保留“最后更新HH:MM”，上海日期从现有`sampled`/TZ取得。
2. 新自动块包在 `<!-- W63 daily auto begin YYYY-MM-DD -->` 与相应end之间。这两个明确marker只管理新格式块；不按旧标题或旧event的正则批量删历史。
3. `commit_record`先走原有fetch/rebase，然后读取最新日记。若同日恰好有一对正确marker，只替换该精确片段；若无marker，沿用原来的自动区锚插入一次；其他全文原样保留。缺半对、重复或次序错误时抛ValueError，不做模糊大范围替换。
4. 去掉旧`if event not in body`逻辑，否则稳定event存在后就永远不更新。仅在最终文本不同才写文件。
5. 给现有`mark`加格式版本常量`w63-daily-auto-v1`，使部署后的第一次自动记录就转换为新的追加一个日块/随后upsert，不必等24个job或15个asset才出现。其余采样、发布节流、index与现有journal-last记录保持。

已有87个当日旧自动段和人工段不追溯删除。首次部署会多一个明确的新日块，此后同日只更新这个块。人工补充放marker外，保留历史细节依赖已有Git提交与原件链接，不新发一套竞争日记。

必要核验可用当前真实日记文本在内存做两次同日upsert：新marker仍恰好一对，marker外原文本不变；下一上海日只多一个新日块；异常marker拒绝改写。无需启动D57 journal，更不启动物理。本次即使代码发布成功，仍应明确D57现有journal进程未部署该版本，不能宣称服务器已停止重复追加。
