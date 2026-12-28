# P14 · 12 月 27 日运动、估计与联合控制

> 以下为原截点记录。全训练树已复核。15:43 时 D57 低于磁盘保护线，旧条件完工时间失效。运行状态请读取原控制器和新票据。 [12 月 28 日审查](../../../../docs/research/20261228-review/README.md) · [20 页 PDF](../../../../docs/research/20261228-review/review.pdf) · [27 批回执](../../../../docs/research/20261228-review/lanes.csv) · [配对结果](../../../../docs/research/20261228-review/pairs.csv)

[中文研究审查 PDF](../../../../docs/research/20261227-motion/review-zh.pdf) · [06.2 进度逐项核对](../../../../docs/research/20261227-motion/phase-map.md) · [研究和协议](../../../../docs/research/20261227-motion/README.md) · [三项 IROS 定义](../../../../docs/research/IROS.md) · [离线中文报告](../../../../docs/research/20261227-motion/report-zh.html) · [同期主线结果](../contact-20261226/walk.md)

[按学习门槛估时](audit/completion.md) · [工作进程、时限和签收审查](audit/README.md) · [实测并行](audit/summary.json) · [逐批状态](audit/lanes.csv) · [分卷证明](audit/published.csv)

## 如何查

每一批有单独提交、任务图和独立工作目录。在 D57 开发目录中执行以下命令，可以查看实际进度。第一条只配置当前进程的环境。状态读取不发单，不修改实验。

```bash
cd /root/autodl-tmp/P14-dev-20261226
source scripts/p14/env.sh
python -B -m p14.motion_status
python -B -m p14.motion_status --json
```

实验由 W61 和 tmux 自主推进。等待上游、等待资源、运行、已计算待上传、回执已齐、独立重算通过属于不同情况。每批推送完成后，才按署名提交从原件和 GitHub 分卷重算，见 [分卷工具](../../../../scripts/p14/certify.py)、[结果读取](../../../../scripts/p14/motion_export.py)、[按父配对](../../../../scripts/p14/motion_stats.py)和[分批导出](../../../../scripts/p14/motion_reports.py)。既有 12 月 26 日晚的预计检查时间不控制任何任务的运行。所有批次的墙钟截止为空，退出会话不会结束进程。

## 登记图

|批次与版本|作用|任务|物理位置上限|接续条件|
|---|---|---:|---:|---|
|[W4](https://github.com/kaiwen123-yang/MCP-RL/commit/297a4f325b7ab2b5b38dd438b736785a82a916aa)|摆期 × 重叠 × 时钟，独立 60 s 复测|450|10880|按 64 主父自动生成仅依赖速度的规则|
|[D4](https://github.com/kaiwen123-yang/MCP-RL/commit/0533828d1572b50b91ef37caf13efe6a1c97a245)|复原旧提前终止|39|532|[全部核验](d4/README.md)|
|[E4](https://github.com/kaiwen123-yang/MCP-RL/commit/55a85c2e53df78894b0a57854494df6effe8041d)|历史输入与未来监督|118|0|[118 项全部核验](e4/README.md)，21 个 GPU 拟合及评分|
|[J4](https://github.com/kaiwen123-yang/MCP-RL/commit/aafcc68ef9bc789a4ccca2ea45c4904e2ab82810)|三种加载和六个后段的全部分叉|641|9344|96 个训练父，32 个开发验证父|
|[B4](https://github.com/kaiwen123-yang/MCP-RL/commit/b55360b9f713a709864f5e89528cd5cb495b769a)|配对的后果预测与事件学习|23|0|只看训练表的机会门槛，最多 10 个 GPU 作业，另做诊断|
|[D5](https://github.com/kaiwen123-yang/MCP-RL/commit/71f25c95a6ade5868f9f1605cd0bd639591fdff4)|下腿与局部压痕的几何对照|97|288|完整固定面板，保留无变化对照|
|[W5](https://github.com/kaiwen123-yang/MCP-RL/commit/1410bc74e9cb0ea71931a61505d6c92ca2e94c3e)|延展沉降图的覆盖范围|37|384|逐父等待 W4 签收，复用相同程序|
|[Z5](https://github.com/kaiwen123-yang/MCP-RL/commit/6326ff202424e960179d8edb95bda00ca662a2f2)|新父上的独立在线实发|322|8768|B4 达标用 34 臂，未达标仍运行 11 臂非学习对照|
|[E5](https://github.com/kaiwen123-yang/MCP-RL/commit/1e9fd5ac2040df936174a7a8e0ac65c17ede4f80)|运动与载荷状态修正的闭环替换|98|2352|E4 的三个 forecast 权重签收|
|[T4](https://github.com/kaiwen123-yang/MCP-RL/commit/72d08fe02eb03ba0c73679a3a91dd12fd51726ed)|跨足沉降记忆的长期方向|65|512|无干预触发的结果明确登记复用|
|[L4](https://github.com/kaiwen123-yang/MCP-RL/commit/5cd9da36903dd12cc93aa49e153ce7eff018e688)|延迟伺服前馈|177|3904|原始、补偿与传感压力，另测长程|
|[G4](https://github.com/kaiwen123-yang/MCP-RL/commit/58d7e20902c210c8d691e81bb708c7b0c8ff0a22)|双点接触力矩可行性与姿态|289|6112|原时序、紧凑节律与延迟交叉|
|[E6](https://github.com/kaiwen123-yang/MCP-RL/commit/2bae5d446a7e4f07aa08504f9ab5d0e908c36568)|软件估计限幅敏感性|49|1152|逐父等待 E5，未使用法向力校正的两臂不重跑|
|[H4](https://github.com/kaiwen123-yang/MCP-RL/commit/43a366167569b23a9d1bfe10c38b728a9fdb919c)|单包读数与全身动量估计|129|3840|G4 主组按已签收的父和材料块接续，已有参照不重跑|
|[A5](https://github.com/kaiwen123-yang/MCP-RL/commit/bb1e21fb426a9d630ebbd380741de961b418edff)|不同探测包预测同一个自然后果|10|0|直接复用 J4 已有父，先训练再读开发验证|
|[D6](https://github.com/kaiwen123-yang/MCP-RL/commit/91e2f5e7ef49629d5a0f7e60cddbbe06dd6e1078)|承重条件下的滑移和牵引|129|4352|W2 全体短和长时序，J4 训练及验证的原后段|
|[U5](https://github.com/kaiwen123-yang/MCP-RL/commit/e0b6623e1040e32f9893a513af50727c6b46f56b)|单包估计、内力试探、策略与反馈联合|216|19648|96 个训练父、32 个验证父、64 个独立实施父，按门槛决定 17 或 40 臂|
|[K5](https://github.com/kaiwen123-yang/MCP-RL/commit/52df752c4712b07b35b0bfde0641732f25fc66de)|实机日志上的速度估计和偏置消融|10|0|L1 工程检查，L2–L9 按整条记录配对，未控制实机|
|[H5](https://github.com/kaiwen123-yang/MCP-RL/commit/329bba749e5bf24ff253505a4a6961efecc25899)|估计力矩标度与闭环积分通路|129|3488|32 个新父，六地面 × 六种估计 × 三个标度|
|[C6](https://github.com/kaiwen123-yang/MCP-RL/commit/fec629143a657d0044d8ad9c0e70a1f63adbbd78)|保护下的程序选择与恢复重排|99|9120|32 个新父立即可排，另 64 个按 U5 是否产生学习权重接续|
|[K6](https://github.com/kaiwen123-yang/MCP-RL/commit/fb1992b5f605ff595b0f5800e66988e8336d03dc)|第七条外部记录的分时域缺测处理|2|0|保留 K5 技术失败，仅重算 L7，再按原签收合并|
|[U6](https://github.com/kaiwen123-yang/MCP-RL/commit/4eea607c78fd5b5a0f4605ae2a9a8ce6aad740d8)|排队执行的联合方案与真实承重窗口|67|7200|32 个新父固定 22 臂，按 U5 学习机会再接 34 臂迁移|
|[K7](https://github.com/kaiwen123-yang/MCP-RL/commit/60a469a1a1b68a9d266c71ddba60ea8056c9a63b)|双脚相互印证与速度恢复|10|0|原九条公开记录，每条 41 种估计条件，L7 长窗缺测保留|
|[B5](https://github.com/kaiwen123-yang/MCP-RL/commit/2eda25b97f5724972352b50297b967ac21183e0a)|在相同候选集合内联合训练探测和后续策略|41|5536|按 U5 门槛决定是否训练五组配对策略并实发，未开放保留两个签收|
|[T5](https://github.com/kaiwen123-yang/MCP-RL/commit/7edcb67b9d107c01f425df74bb045cf9956155ed)|格长与原点的跨脚材料历史对照|65|1808|等相应 T4 父签收，复用 256 个已有位置，另含 16 个身份复演|
|[H7](https://github.com/kaiwen123-yang/MCP-RL/commit/34af48a5befce14add8501854e241cdce8f362e3)|同一恢复估计器进入实际行走、排队和策略控制|164|4352|逐父复用 H5、U6 和条件 B5 的入场与原对照|
|[K8](https://github.com/kaiwen123-yang/MCP-RL/commit/15189a266b67ceb699fdf0e56a9aaf337c31383e)|同一漂移历史上的延迟启用与重新捕获|5|0|原九份输入中全部四条触发记录，原真值窗与一次重置对照|

27 批共 3,481 项任务，包含最多 46 个 GPU 拟合作业，物理登记位置最多 103,572。此表不含 W2/W3 已完成的 396 项，同样不把工程预检算成独立任务。每个模型训练作业可以包含多种网络、重复和误差评估。模拟位置、原件计数、独立父和真实机器人试验数不能相加。

## 结果读取规则

[A/B/C 联合机会](../../../../docs/research/20261227-motion/joint-audit.md) · [四条恢复](k8/README.md) · [T4 完整 64 入场](t4/README.md) · [K7 的 L3 原始案例](k7/README.md) · [C6 原始分数与实发](c6/README.md) · [原九条里程计记录与缺测处理](k6/README.md) · [E4 全部核验](e4/README.md) · [速度漂移的逐拍下界](../../../../docs/research/20261227-motion/basin.md) · [W4、L4、G4、E5 的前缀诊断](opening/README.md) · [U5 训练反例视频](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p14-u5-view-20261227) · [U5 分叉与过早排除](u5/early/README.md) · [实机日志与估计漂移](../../../../docs/research/20261227-motion/K5.md) · [W59 与 W63 逐帧核对和恢复](history/README.md) · [Go2 和 Go1 记录的采样时钟](sensing/README.md) · [同速步态与控制代价](gait/README.md) · [D4 已核验的终止分解](d4/README.md) · [W2 配对回放](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p14-walk-view-20261227) · [W2 与 W3 全表](../contact-20261226/walk.md)

- 以物理入场为聚类单位，先在父内对指派的材料或时钟求差。95% 区间基于等权父有放回百分位重采样，20,000 次，种子 20261227。效应正负按数值差，不把时间、功、滑移和错误数增加解释为改善。零分母或完全缺失的连续指标不推断。分组比较属于开发诊断，不作多重比较后的全局显著性声明。
- 运动、严格承重门槛与数值残差分别报告。连续代价重点比较双方都走完全程的对子，报告其样本数以及对应全体失效情况。完成者比较存在幸存选择，未完成路径的低能耗不计为节能。对规定速度跟踪和滑移上限另作敏感性，不取代原判据。
- 一份作业输出可以被多个对照引用。入场、指令、真实载荷、逐拍轨迹、训练与恢复输入继续保留。上传后只回收有原件恢复证明、当前任务不再依赖的诊断副本。[W2 视频发布回执](walk-videos.json)与[渲染副本回收](walk-reclaim.json)分开记录。
