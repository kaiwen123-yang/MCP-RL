# Codex 启动提示词：W62 六线并行，贯通可实现控制与材料历史

日期：2026-11-30，Asia/Shanghai。以下正文可直接复制给执行端 Codex。W62 的详细预算与条件见 [研究计划](S1_W62_RESEARCH_PLAN.md) 和 [机器合同](../experiments/terrain_memory/s1-w62-research-contract.json)。本文件发布时 W62 尚未启动训练/物理。

---

你正在继续 kaiwen 的 MPC+RL 项目，GitHub 仓库 `kaiwen123-yang/MCP-RL`。请读取最新 main，直接实现并执行已经具备条件的 W62 工作，不只给建议、空框架或一个探针。我要一次成组解决问题，同时推进 PANN/材料、步态、MPC、WBC、策略和联合训练的方法研究。稳定行走是底座，最终目标是同一地块历史的跨足复用带来真实控制收益，再检验效率、实时、鲁棒、泛化和 Go2＋NX 部署。

## 1. 先读取并核清身份

依次读：

- `AGENTS.md`
- `docs/S1_W61_REVIEW_20261130.md`
- `docs/S1_W62_RESEARCH_PLAN.md`
- `experiments/terrain_memory/s1-w62-research-contract.json`
- `results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/current.json`
- `results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/reviews/W61-review/handoff.json`
- `docs/research/20261130-w61-review/README.md` 及 code/experiments/literature、原失败矩阵和视频账本
- `docs/TERRAIN_MEMORY_PLAN.md`、`docs/S1_ALGORITHM_REDESIGN_RESEARCH_20261126.md` 的长期目标
- `docs/S1_DAILY_WORKLOG.md` 的最近可读总结与实际执行事件

审查快照是 `1fd85c6c64dcbca81076733ed79718b03ccd4fa5`，20:28 最新提交只新增归档回执，科研索引观察时刻为11月30日00:00:16。W61终评已settled_with_blockers，不能把旧README“执行中”当现场。先查D57实际job/PID/tmux、物理时钟、工作树修改、资源和租约；保留仍有效的W61原任务，禁止重复启动、热换后端/权重或宽前缀kill。W62因控制器/任务权限/协议变化建立新身份，不能拿新语义补进旧训练头。

## 2. 已核出的事实，不再重复旧TODO

- W61正式E仅七个头达到8192，used59392/73728；另有Fisher20992。112个终评=40原E30/E60通过＋59完整机制不达标＋13技术中断。完整59回合都完成23次身体穿越并回家；708目标=308无source＋265有source无pair＋35有pair不达标＋100达成。
- 13中断原件=8个WBC4000次到限、4个材料目标载荷越域、1个近零目标brent区间同号。七份可得失败矩阵原硬约束LP可行；还需原环境同预算求解验证。
- 四个材料错误target约1322、4835、109248、25749079N，而measured约64–77N。原无约束lstsq→WBC前反解→QP缺材料上界是确证缺口；精确病态来源仍需原状态分配矩阵/SVD/wrench复放。
- 等式消元已救回一个A/orbit E60，但E/C/F未统一使用；不要再只交旧36.774/14.9s探针。
- 50k模型补评、隐式PD/FK/构型修正、物理响应残差、RNG修复、weighted-mean MPPI v2均已做。世界模型长时域仍不可信；C八条history在第一决策前中断。
- F已真实做48pairs/96query/12次A+C同时更新，但query仅.76s，unseen四臂均3/6，joint总cost更差。不要再只交同样的短演示。

## 3. 按计划同时展开六条线

公共X由D主责、A/C配合：将既有等式消元、原坐标残差和正确warm-start纳入统一新底座；把同一因果材料可达力域接入MPC、受约束wrench分配、WBC和反解；处理近零根边界，区分reference不可达与物理失败。首版使用冻结名义先验/已有observer，不等新A学成。分别登记消元-only和完整C0，自己取得A/B原E30→E60及条件后继。不能靠裁日志、放宽plant硬界、伪造接触或长时间停步过关。

A：材料c/z分离、条件本构和响应空间适配；冻结PANN/KV/NNLS/embedding/low-rank同信息比较；短视界执行模型按排序、critic、梯度三个角色分别验证。

B：先供C/E/F可用的公共B0轨道库，同时独立研究B1足印轨道/真实接触反馈/可行过渡。旧12-target原样保留，新可达source→release→异足reload协议先登记。记录机会、pair、match和真实收益；不事后改目标。

C：同材料情景和可达力域下，拓扑保留GPU候选＋有限步精化；与强CPU QP、正确MPPI、多初值局部法等预算比较，量化QP/WBC投影是否抹掉动作差异，必须真正发生材料history决策。

D：公共求解修复之外，研究可实现任务惯量/部分解耦和混合内模；与ESO、几何、phase及组合做匹配扰动对照，完成B×D 2×2。

E：冻结同观测/critic/权限/奖励/底座，PPO、SPO、E-Fisher、E-nominal、E-exec五臂×6201/6202/6203×8192，共122880 planned distinct real used。名义几何和post-QP响应用同一新动作空间；未来相位响应及其估计成本有明确有限预算。2048/4096/8192记曲线，不按短期收益筛seed；15头预登记120个旧机制长窗，阻塞/未运行如实保留。

F：用完整16s历史query，A把c/z/承载恢复信念传给C，不能只传刚度标量。共享真实support与物理起点，±候选各自按自己的A参数重新K步适配，真实query各自执行。四种训练方式×6281/6282/6283×12轮=144pairs/288query；按等真实query比较，块更新次数单列。12冻结头×8未见实例=96评价；simultaneous三头×8实例×4初始/训练后组件组合=另96个2×2，query不训练。正式缺source/pair仍记task_unmet和原分母，不删掉或重采。

具备条件的A+C、B+D交互同轮推进，不要求每个单模块先正收益，也不等待B1/D1成熟才给C/E/F共享B0。每线一个主实现及强对照，不做无依据大网格。各自缓存/checkpoint独立，原始数据只读共享，公共接口/配置/日记由一个整合者合并。

## 4. 用好25核CPU和96GB显存

六条研发线共享一个动态物理池。W61实际峰值16、14槽有有效窗口；末6槽为空闲回执，不是最优证明。现场以其他项目余量、CPU/RAM/VRAM/IO/磁盘和真实吞吐准入，按8/10/12/14等已测档位扩缩；16需资源支持。双collector原子占2槽，单评价1槽，native workers全计量，不各建一个六槽池。

GPU用于批量材料/WM拟合和候选预测，CPU跑当前物理/OSQP；不为占满显存重复已证慢的细粒度GPU本构。视频在物理释放后制作，压缩/上传另计资源。可用2、3或6个开发任务，代理数与物理进程数分开。阻塞一条时继续其他独立线，已经有ready任务和余量就持续推进。

## 5. 长期运行与交付纪律

所有新后台必须 `deadline=null`、`wall_deadline_enabled=false`、`kill_on_conversation_end=false`。不设任意墙钟完成时间，不因对话结束kill。保留预登记样本/更新/自然物理预算、物理/数值终止、单次控制计算预算及我的停止指令。

完整实际结果、失败、未运行、视频/原件/模型、配置、代码身份都交付。串行整合最新main正常push，不强推。大原件从执行端增量直传GitHub Release并核size/digest/URL；GitHub核验后不在我的电脑再下载、复制、镜像或归档。不自动迁移/删除被引用原件，不干扰其他项目；已有另行授权H任务按原合同处理。

每天只更新 `docs/S1_DAILY_WORKLOG.md`，上海日期＋唯一事件ID。先写可读总结，再记目标/假设、具体改动、命令/环境/版本、当日新增及累计数据、解决/未解、负证据、视频PTS、资源与并行、论文落实、GitHub回执和下一续接点。不要机械复制相同累计数当新工作。

最终分别报告“做了什么、实际跑到哪、哪些问题已解决、哪些仍不成立、真实资源收益、GitHub链接、下一具条件动作”。按完整计划持续完成本轮具条件后继，不以一次小修或一次probe作为交付终点。
