# P04 仿真执行与复算

[联合实验统一入口](JOINT.md) · [一页看懂两条研究线](OVERVIEW.md) · [已核结果与方法取舍](RESULTS.md) · [独立实测复核](audit/母端研究结论.md) · [原生](audit/原生/P1到P4执行复核.md) · [力觉](audit/力觉/力觉三种子复核.md) · [材料](audit/长期/长期线复核.md) · [每日工作日志](../../S1_DAILY_WORKLOG.md)

本页用于查找代码与回执。各复核表有独立的采样时间。读数以各表对应的时间为准，未发的分支不记作物理失败。P04 仅在 D57 仿真和离线运行。

| 研究问题 | 执行与核验入口 |
|---|---|
| 低偏航停走 | [四臂原生执行](../../../scripts/p04/native_p1.py)与[逐支审计](../../../scripts/p04/native_review.py)。独立复核对卸载窗口的定义较严，按各自口径保留。短停首先检验制动和恢复，长停另看末 200 ms 与实际受力。 |
| 等待时长未知的受扰恢复 | [P2 与 P4](../../../scripts/p04/native_p2.py)共用父。原始 00、15 侧重接口。父 15 的入场最低一拍不足 0.05 m/s，必须分开解释原分和后续恢复。C 是共享首力的离线双情景候选，计算开销单列。 |
| 高偏航换向 | [P3](../../../scripts/p04/native_p3.py)记录原拒绝。[P3U](../../../scripts/p04/native_precision.py)重建相同父和拒绝前缀，修正范围只含未加偏置的通道且最多 16 个相邻浮点值。[P3F](../../../scripts/p04/native_follow.py)仅取原树和修复树均未发的臂。三者不能相加作新样本。 |
| 刚地策略执行 | [E11 剂量](../../../scripts/p04/e11_dose.py)、[五档计分](../../../scripts/p04/e11_compare.py)与[原始面板复核](audit/dose_check.json)。[E12 行为判据](../../../scripts/p04/E12.md)和[有限接力](../../../scripts/p04/queue.py)冻结后按同预算推进。 |
| 力觉权限 | [单次任务入口](../../../scripts/p04/force_job.py)、[留出计分表](../../../results/terrain_memory/p04/force/comparison.csv)、[CPU 计时](../../../results/terrain_memory/p04/force/timing.json)、[困难否例](../../../scripts/p04/force_negative.py)。仅影子判定。原始表中 R2 末次仅剩 30 ms 的记录应另列右删失。 |
| 同址材料 | [压力积分](../../../scripts/p04/material_pulses.py)、[只读排名修复](../../../scripts/p04/material_rank.py)、[按父留出的 B10](../../../scripts/p04/B10.md)、[自然剪切配对](../../../scripts/p04/material_shear.py)。观察到时龄效应，当前四父没有同龄、同高压力历史引起的动作翻转。 |

## 同一窗口下的力觉 Transformer

[实时汇总与三种子表](../../../results/terrain_memory/p04/transformer/README.md) · [模型与训练程序](../../../scripts/p04/transformers/transformer_train.py) · [旧模型同窗复算](../../../scripts/p04/transformers/legacy_readout.py) · [核验脚本](../../../scripts/p04/transformers/verify_scores.py)

每个模型固定 3,072 次 AdamW 更新，每次 2,048 窗。时间注意力分 9、33 拍两组，按腿编码的 33 拍模型再比较直接估计与物理残差。R1 和 R2 均从第 33 拍开始评分。旧网络沿用各自固定权重，训练量和模型参数量不同。中位数和 10% 分位数单列，报告计时命中、严格命中、报告当拍未持续和漏报。未以 R2 选模型。

[65 拍同窗对比](../../../results/terrain_memory/p04/medium/README.md) · [随机域实测](../../../results/terrain_memory/p04/domains/README.md) · [已核高层策略动作](policy/README.md)

[力觉与步态交互复核](LF/力觉与步态复核.html) · [双足连续承重研究设计与文献](LF/研究设计与文献.md) · [LF65 模型](../../../scripts/p04/large/large_model.py) · [独立传感扰动评分](../../../scripts/p04/large/large_eval.py)

## 如何核验

[小件快照](../../../results/terrain_memory/p04/snapshot.json)按 W61 作业列出路径、状态、物理与训练进度及回执摘要。[GitHub 大件目录](../../../results/terrain_memory/p04/delivery.json)按 D57 往 GitHub 直传时的资产 ID、标签、文件名、字节数及 SHA-256 记录。未做大卷全量回读。取证步骤见[发布源码](../../../scripts/p04/delivery.py)，不重发已执行的身份。B09 在原始积分完成后因排序索引错误退出，B09rank 绑定同一批输入、能量和多分辨率结果，原错误与新回执均保留。

独立审核来自同一项目的复核端。保留各自目录结构与保守分母，仓库路径和链接已改为可移植入口。部分脚本需要访问原 D57 只读数据以及该版本的 Python 环境；按文件内说明选择相应目录。回执有新旧截面，不以快照替代 W61 原始租约。

## 极端物理域与长短制动

[XDR 的 72 个不同起点、同父四臂、实际分母与回执](../../../results/terrain_memory/p04/xdr/README.md)覆盖低摩擦、偏心载荷、初始侧速、偏航角和组合留出。沿用冻结 PPO 和原生保护，评估制动 500 ms 与隐蔽等待 1,500 ms 后的恢复。未进场和技术错误均在原分母中保留，按实际执行证据单列。

## 本轮终局

[三种子控制消融](../../../results/terrain_memory/p04/e12/README.md) · [72 个独立物理起点](../../../results/terrain_memory/p04/xdr/README.md) · [跨分支 X5 离线复核](../../../results/terrain_memory/p04/x5/README.md) · [完整实验快照](../../../results/terrain_memory/p04/README.md) · [393 个资产核验](../../../results/terrain_memory/p04/release-audit.json)

P04 和 X5 共用的 D57 发布队列已在全数签收后正常退出。P05 原始训练、材料和评价记录保留在[独立研究分支](https://github.com/kaiwen123-yang/MCP-RL/tree/p05-scale-20261213/results/terrain_memory/p05)。本页只记录仿真和冻结轨迹的读数。
