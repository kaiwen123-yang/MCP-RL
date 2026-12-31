# 核查范围与复算说明

[返回结论](README.md) · [实验沿革](history.md) · [下一步设计](design.md)

2026-12-31 北京。所有统计来自既有记录。计算版本 [c803d63af28f](https://github.com/kaiwen123-yang/MCP-RL/tree/c803d63af28f8fe42d49ddb6e37f6b0d8cec0cdd)，审查基点 [dead53499](https://github.com/kaiwen123-yang/MCP-RL/tree/dead534990b150e2fd80d746ef2b5c074a03647e)。本页新增的分层和对比均属事后探索。引用原报告的旧批结果按其日期、对照、入场与状态来源解释。

## 1　仓库、分支与发布

|对象|核查方式|范围|
|---|---|---|
|Git 历史|以 GitHub 的 24 个分支和 422 个标签为锚，对 D57 已有检出和缺少的三个归档分支做对象检查。按类型、正文长度、零字节和解压内容重算 Git 对象 ID。|主线 11,011 提交。所有引用并集 11,062 提交、88,658 树、39,274 文件对象，共 138,994 对象，错误 0。文件对象正文 20,463,700,535 字节。|
|当前路径|按审查基点的树统计，目录分为不重叠的组，一级目录的直接文件可能自成一组。|21,534 条路径，1,968,424,018 字节，含 16,986 条结果路径和 800 个 Markdown 文件。[路径分组与导航](paths.csv)|
|公开 Release|按页读取公开发布记录内已上传资产的身份、名称、长度和摘要。|422 个公开版本，56,666 个已上传附件，7,093,676,632,015 字节，含 1,608 个直接 MP4。[完整公开发布清单](releases.csv)|
|Q8 附件|另外读取 [Q8 资产端点](https://api.github.com/repos/kaiwen123-yang/MCP-RL/releases/503992596/assets?per_page=100)，按页核对 ID、名称、长度、摘要和状态。|778 个 uploaded，86,730,670,080 字节。另有 3 个 starter 均有完整正式文件，留存历史错误。没有待传的正式分卷。|

公开清单不含未发布草稿。已上传逻辑总字节不去重，不表示磁盘实际占用。发布列表内嵌附件可能省略未完成占位，不能用上表断言所有历史上传尝试都成功。清单中的 manifest_sha256 由各版已上传项按 (资产编号、文件名、长度、GitHub 摘要) 升序排列，以紧凑 UTF-8 JSON 数组编码后计算。逐字节检查用于 Git 对象完整性。研究内容按相关路径、日志、指标和关键实现交叉核查，不能解释为逐行审稿或重新下载全部历史原卷。

公开发布按 UTC 发布月份分组，10 月 18 版 2,510 件，11 月 109 版 31,217 件，12 月 295 版 22,939 件。其中 186 版标签以 p04-dev- 开头。历史恢复记录另见[12 月 27 日分卷核验](https://github.com/kaiwen123-yang/MCP-RL/commit/3c97900736ddf4c8e5fb846ea46f7345d647a17f)、[12 月 28 日入场诊断](https://github.com/kaiwen123-yang/MCP-RL/commit/a78c35966adbc7ca5e4715373e0c164c29af823c)和[W63 及其他诊断](https://github.com/kaiwen123-yang/MCP-RL/commit/2cb846e1549c68a2db7b9fa51e742efc0ae3595f)。不要把既往清理记录视为现有路径可删的证明。

## 2　运动和模型复核

- [完成与权重](../20261231-q8/proof.json)、[作业时间](../20261231-q8/jobs.csv)、[上传凭据](../20261231-q8/receipts.csv)和 [Q8 登记](../../../experiments/terrain_memory/p14/q8-protocol.json)分别对应计算、拟合和发布。D57 最后完成快照为 04:38:32，active 为空，等待上传为零。原 p14-q8 会话已退出。保留发布服务，旧 M8 在 HOLD 下无计算。它的 3 处错误、191 个阻塞和 1 个新状态不属于 Q8 未完成工作。
- 逐项取 D57 的 control 作业 data.json 对照 [cases.csv.gz](../20261231-q8/cases.csv.gz)。键为入场、格号、地面和方案。核对合格、三项全过、按时、低滑移、完成、步数、未通过承重检查次数、超时拍数、主动选择数与终止码。42,176 行，无缺行或上述字段差异。
- 转弯专项对完整 Q8、关修正、P8-later 与规则共 2,048 条原轨迹和 2,048 个对应余量记录重算 SHA-256，与各自计算票据相符。30 份 actor.npz、30 份 world.pt、冻结后的 q8-policy.npz 与训练、验证 set.npz 分别重算摘要，与对应的作业数据相符。未反序列化执行模型，未重新训练。
- N8 的 5 段、O8/P8 的 9 段和 Q8 的 8 段指定回放均完成解码，分别 1,260、2,580、2,400 帧。Q8 八段逐项按 [media.json](../20261231-q8/media.json)核对摘要，重点核看 18140、18117、18525 和 P8 17797 的回正片段。解码覆盖与人工语义判读分开。早期影像沿用历史核验资料。
- [对照设计](../../../scripts/p14/q8_motion.py#L64-L125)及[时间与接触](../../../scripts/p14/o_trot.cpp#L326-L378)按实际编译路径阅读。高层两次决策、命令排队和子步作用不可简单相加为同一时间。部署权重与训练目标见[门控及导出](../../../scripts/p14/q8_learn.py)和[折外预测](../../../scripts/p14/o8_learn.py)。

## 3　如何复算新增结论

### 对照结果

[turn-pairs.csv](turn-pairs.csv)每一行对应一个转弯条件。前九个方案字段为原运动合格指示。Q8_minus_off 为 Q8 减 no_handover。all9_failed 为该行九个方案均未合格，common4_failed 仅取完整 Q8、no_handover、P8_later、rule。last_group 首先取[逐脚表](../20261231-q8/foot_pairs.csv)的 Q8 回正触限分类，没有该行时按其他触限、其他物理终止、走完未合格、通过分别记为 limit、other、complete_bad、pass。RL_zero 对应 never、第二只脚 RL 且起摆后最大采样载荷为零。actual_T 以秒计，first_event、first_adjust 为 2 ms 的拍号，缺项沿用原始记录。

[effects.csv](effects.csv)共 453 项探索性比较，使用 0.9 m/s 的 long 和 cross。按 parent、cell、field 严格配对，先算每个条件差值，再取每个原始入场内平均。每个对比用相同起始种子 281228，以 NumPy default_rng 有放回抽取完整入场 5,000 次，均值的 2.5% 与 97.5% 分位作为区间。报告百分点。没有做多重校正，不代表新入场确认。二值差中 won 与 lost 保留双方独有合格条数。加权差和高阶交互留空，不能读作零。可以对照[原配对表](../20261231-q8/paired.csv)。

长程 8 格依次用 Q8、no_handover、BN_transfer、BN_base、DA_transfer、DA_base、DN_transfer、DN_base。B 为多步监督，D 为直接回报，A 为允许主动且经门控，N 为固定自然前段，transfer 为开启本轮三项换脚修正，base 保留风险重选且关闭这三项。每个主效应等于其四项开减关差值的平均。三阶差分的系数按上述顺序取 +1、−1、−1、+1、−1、+1、+1、−1。三组控制器平均的 handover_mean_3 使用完整 Q8 对关修正、规则加修正对规则、P8-later 加修正对 P8-later。各组共用原始入场。

### 分叉和预测

[selection.csv](selection.csv)逐行保留 128 个验证条件。使用 P04-dev-PX14Q8-validation 的 set.npz 与 data.json。以 q_valid 判断到达，在每个到达条件用 original 大于零表示原判据合格，keep 表示训练与冻结验证使用的许可。pass_bits、screen_bits 和 legal_pass_bits 均按自然、加载、加载加牵引顺序以斜线分隔，每组从左到右对应后段 0 至 5。front 为实际选择的前段索引 0、1、2，分别映射控制码 0、3、7。后段 0 是原节律和原分力。优先按未到达、无实测通过、仅被筛分支通过、前段丢失、后段丢失、选中合格记账。未到达的 7 条保留为空，未加入 121 个可评条件的统计。

[screen.csv](screen.csv)取 7 个仅被筛分支能通过的条件，逐一读取对应分卷 field 下 trace.npz 的 events，核对其摘要与 set.npz 的许可。按每个前段记录的 200–247 列重排成 6 行 8 列。当前和备用的合力与力矩归一化残差分别取第 0、3 列，行程余量取第 5 列，许可为第 6 列，列号从零开始。与各分支原始运动、三项全过和轨迹摘要相连。参见[评分代码](../../../scripts/p14/j4_return.hpp#L141-L160)、[许可修正](../../../scripts/p14/c6_reserve.hpp)和[训练表读取](../../../scripts/p14/p8_learn.py#L6-L29)。

[prediction.csv](prediction.csv)读取 P04-dev-PX14Q8-gate 的 set.npz 和 5 组各 6 份拟合的 actor.npz。在每个种子下，仅取可达条件里没有抽到、仍允许的后段。MAE 与 RMSE 以预测值减训练分数计算，baseline 另用其原训练目标 prior，不能将不同目标的误差直接排名。mixed_menus 要求相同入场、地面与前段中既有合格又有不合格的未抽中允许动作。top1_on_mixed 为预测分数最高者实际通过的比例，mixed_regret 为最高实测训练分数减所选训练分数的均值。regret 的分母改为至少有一个未抽中允许动作的集合。取六种子平均，折外数值用于诊断，不能等同正式测试或冻结后策略表现。

[作业原件所在的公开发布](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/p04-dev-c803d63af28f)按作业名和[回执表](../20261231-q8/receipts.csv)索引。需要复查哪个动作就按入场、地面、版本选择原卷，不另建一份全集。
