# MCP-RL 研究与运行

<!-- P14 live -->
**2026-12-28 北京 · 联合训练树、速度恢复与后台交接**　P14 仍在 06.2。J4 和 U5 各前 32 个训练起点的主动与自然观测区分了相同的世界。U5 的 37 次端点失载有 20 次在第四次换支之后。K8 四条原始回放已签收，持续承重是强对照。后台训练没有结束时限。 [进展与证据](docs/research/20261227-motion/README.md)
<!-- end live -->

[中文研究审查 PDF](docs/research/20261227-motion/review-zh.pdf) · [06.2 进度逐项核对](docs/research/20261227-motion/phase-map.md) · [英文技术补充，含 E4 与外部记录](docs/research/20261227-motion/iros/supplement.pdf) · [IROS 英文工作稿，证据截止 D4](docs/research/20261227-motion/iros/paper.pdf) · [12 月 27 日逐拍证据，下载 HTML 打开](docs/research/20261227-motion/report-zh.html) · [任务及签收](results/terrain_memory/p14/motion-20261227/README.md) · [近期文献](docs/research/20261227-motion/literature.md)

[12 月 26 日历史复核，11 页 PDF](docs/research/20261226-p14/overview-zh.pdf) · [离线证据索引，下载 HTML 后打开](docs/research/20261226-p14/evidence-zh.html)

## 当前运行和检查

先读[训练树复算](docs/research/20261227-motion/joint-audit.md)、[K8 同状态恢复](results/terrain_memory/p14/motion-20261227/k8/README.md)和[后台估时](results/terrain_memory/p14/motion-20261227/audit/completion.md)。前 32 个训练起点只作诊断，不能代替原定 96 个训练父的拟合许可。保留端点与前段冲量两套检查，原验收条件不动。估算日期不写入训练时限。若磁盘保护触发，先查本项目原件和剩余任务，不能降低原有保护线或动其他项目。

在 D57 的 P14-dev-20261226 检出加载 scripts/p14/env.sh，运行 `python -B -m p14.motion_status --json` 和 `python -B -m p14.study_audit` 读取当前状态。先看[交接](docs/research/20261227-motion/handoff.md)、[登记表](results/terrain_memory/p14/motion-20261227/README.md)及[逐件复核](results/terrain_memory/p14/motion-20261227/audit/README.md)。网页与提交内的数字都有截点，不能当作实时进度。

- 已部署 J4→B4→Z5、E4→E5→E6 和 U5 采集、拟合、交付。U5 门槛还控制 C6 的学习臂、U6 的迁移和 B5 的联合训练。机会由原训练表判断，缺少机会按原图跳过。B5 的原对照与新策略共用抽签和原世界模型。
- W4 拆分节律和指令等待，W5 按需扩展空间。L4、G4 核对伺服和支撑轴几何。D4 的 491 个机身或非足接触终止中 483 个先记录小腿，勿统称倾倒或取消判停。T4 与 T5 是 T-RO 材料假设复验，使用原 W2 起点。以上不计为 A、B、C 的独立贡献。
- 已分配编号包括 14400–14927。U5 占 14928–15119，H5 占 15120–15151，C6 规则臂占 15152–15183，U6 占 15184–15215，B5 另留 15216–15247。C6 学习臂复用 U5 实施父，U6 迁移复用本批入场，H7 复用 H5、U6 和 B5 原父。其他具体范围看各版登记图，不得把引用当成新的独立入场。
- K5 第七条记录的 2 s 窗没有真值覆盖，原技术错误和阻塞保留，K6 已补齐可评估主窗。两批共 11 份原件均已核验，不手动重跑 K5。K7 不给新增估计器输入足压、计划接触或动捕，H7 在同版仿真测真实运动影响，K8 在同一个坏状态后才启用纠正。这些公共记录都已见过，不能称作新盲测。

## 当前外部验证

先看[运动与联合研究](docs/research/20261227-motion/README.md)与[W2、W3 核验](results/terrain_memory/p14/contact-20261226/walk.md)。原交接中的时间只用于当时复查，396 个任务已全部签收。W2 的 16272–16319 和 16328–16343、W3 的 15808–15903、W4 的 14400–14527 均已分配，旧队列不重发。以各版本登记表和签收为准。

从[接触与任务协议](docs/research/20261226-contact/README.md)和[签收结果](results/terrain_memory/p14/contact-20261226/README.md)继续。原 27/96 和 92/96 只提供物理敏感性，不能按运动成绩认定地面真实。J3 不作训练集。选择任务不得用任何方法的输赢倒选地面，训练域与评价域分开，保留湿滑无效、未曝光、延迟与异常步态。

## 研究定义和前序证据

1. 先核对 [现场与结论](docs/CURRENT_STATE.md)、[三项创新的准确定义](docs/research/IROS.md)、[联合学习](docs/research/20261227-motion/B5.md)、[决策时钟](docs/research/20261227-motion/U6.md) 与[本轮证据](results/terrain_memory/p14/motion-20261227/README.md)。[原始 06.2 计划对账](docs/research/20261227-motion/phase-map.md)、[12 月 26 日前序结算](results/terrain_memory/p14/round-20261226/README.md)、[历史和 Release](docs/research/20261226-p14/history.md) 只按相应日期和版本读取。
2. 用户目标为未知地面上的 Go2 连续运动。A 主动加载和牵引探测与限时重选，B 同父物理分叉校正的多步世界模型和事件强化学习，C 提交前全身可执行性及恢复反馈。IROS 优先，保留 T-RO 长期目标。方法、网络和控制求解器可替换，三项科学问题不改。受限估计、仿真模型修正、硬地走稳和大量训练都不能替代三项独立闭环增量。
3. 运行前查 GitHub 当前分支头、D57 活动进程、工作树与已有改动、W61 实际租约、资源、发布队列和可用空间。处于已签收、条件跳过或 HOLD 的原队列不重发。早期报告中的“当前”和“下一步”按当时日期解释。J2、J3 和 B2 不是恢复 06.2 的旧 J。P4 原始汇总失败有独立复核，Z3 记录失败由 Z4 恢复。原 P 的空闲控制器已结束，HOLD 保留。旧 I 和 R 的 HOLD 不改动。
4. 只按用户本次明确的授权范围推进。现有工作为 D57 仿真，实机和外部部署另立实验条件。开发样本与正式留出隔离，按物理父、材料、路线分组。J2 的新学习机会未达标，B2 五个拟合全部条件跳过。J3 是独立的开发检查，不使用其结果拟合或选择策略。不得将 16200–16271 作为新的未见起点使用。
5. 论文按实际可见信号、状态来源时间、实际命令和物理模型分列。旧几何接触、上一子步速率和受约束联立模型分别汇报。后者只是数值对照，尚未用真实材料校准。保留 0.9 m/s 主测试、低速和高速压力分组，1.2 m/s 尚无可靠延迟资格。记录进入材料、整段运动、真实承重、速度门槛、路程代价和后续丢失的恢复事件。控制器自身的判断与独立评分不能互相替代。

## D57 与交付

- 通过 SSH 别名 autodl-d57 工作，保持 CODEX_HOOK=0。在服务器独立开发目录复用依赖、原始轨迹和检查点。不要把用户电脑变成训练仓库或大数据归档。优先使用 AutoDL 官方学术加速入口，若平台已停止服务，记录实际访问路径。不要写入密钥、个人资料或对话原文。
- 用一个已推送并核验的提交冻结一个批次，固定任务所有者和票据。tmux 中用依赖关系自动衔接，按 W61 实测 CPU、显存、内存与 I/O 余量并行，目标 12–15 路，数学库单线程，尊重共享项目和原有全局资源上限。不能为了占满显存启动无科学意义的工作。计时和排队与科学完成分开读。
- 保持 deadline=null、wall_deadline_enabled=false、kill_on_conversation_end=false。每条仿真自身的物理时域、样本数、求解精度、动作锁定时间与科学判据照常生效。负结果、指令未改变、提前失载、未入场、超时和技术失败原样保留。
- 每个里程碑按北京时间更新 [每日工作日志](docs/S1_DAILY_WORKLOG.md)、README、AGENTS.md、当前状态、实验和结果入口，再提交并核验 main 与 p08-iros-20261215 的快进同步。用户新改动优先合并，禁止强推覆盖。
- 原始分卷由现有 P04 发布端增量提交。先校验同源签名、远端身份、大小、摘要和成员清单，再回收经确认没有后续依赖的诊断副本。上传失败保留原件。保留完整运动、命令、积分状态、模型、训练恢复状态和失败记录。已按清单移除的成员只能依原分卷恢复，不重新打包成另一个原件。

[上版交接](https://github.com/kaiwen123-yang/MCP-RL/blob/ac3fbe6145da4fc23eb71f152c5cf643752ee82e/AGENTS.md) · [06.2 及以前](https://github.com/kaiwen123-yang/MCP-RL/blob/549175c603c198534b3c0cc98d1eed566e5bcd6e/AGENTS.md)
