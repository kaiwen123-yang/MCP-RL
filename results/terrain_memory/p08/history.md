# MCP-RL 历史证据与 P08 起点

核对范围为 2026 年 12 月 15 日北京时间 17:27 左右的公开快照，止于 P07 结案。所有科学数值均为对应历史版本的仿真或离线结果。不同代控制器、开发起点、停令与判定条件分别记账。

## 稳定行走已取得，学习增量仍需证明

P08 值得推进的是**相同状态下能否在风险前做出实际不同的动作，且改善整段后果**。既有稳定路线提供强对照。原生整机、刚地关节策略和局部材料试件的控制权限与观测不同。每条线先与各自最强固定方案比较。不要从另一平台移植成功率或风险阈值。

| 历史与对应原件 | 已经知道的事 | 下一轮保留的检验 |
|---|---|---|
| [10 月研究问题](https://github.com/kaiwen123-yang/MCP-RL/blob/4b8115ea0ce5274e3b6edab911321deeab765ef3/docs/research-mainline-2026-10-13.md)、[三种子反馈](https://github.com/kaiwen123-yang/MCP-RL/blob/4b8115ea0ce5274e3b6edab911321deeab765ef3/notes/learning-pilot-2026-10-15/results/per-seed.csv)、[PPO 机制](https://github.com/kaiwen123-yang/MCP-RL/blob/4b8115ea0ce5274e3b6edab911321deeab765ef3/notes/ppo-mechanism-2026-10-16/results/per-seed.csv) | 已构造逐块更新停滞、联合解接近零代价的算例。三个反馈学习种子均未胜过经验证选出的经典增益。可行采样 12 组零违规，惩罚组约 29.58%–42.04% | 要有相同约束的解析或固定对照，记录投影前提议和投影后执行 |
| [Go2 公平组](https://github.com/kaiwen123-yang/MCP-RL/blob/4b8115ea0ce5274e3b6edab911321deeab765ef3/notes/go2-fair-2026-10-19/analysis/all_22_metrics.csv)、[R1](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/tm01-r1-evidence-20261022) | 18 个主条件和 4 个模型诊断分列。频率收尾比较中固定 2.4 Hz 成功 28/50，自适应 22/50。未完成全部复现 | 速度权限、驻停终点与统一预算决定比较是否公平 |
| [R2 多历史](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/tm02-multihistory-evidence-20261023)、[S0 双垫](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/tm-s0-contact-oracle-evidence-20261023) | 理想材料 20 个留出路径的应力 MAE 中位数从 0.23449 下降至 0.03497 MPa，恒选较早方案也能 6/6。S0 只有 72 个确定情境，含模型重复的 6,048 个预测 | 除预测误差还报选择遗憾、最优固定策略与事后上限 |
| [S1 接触](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/tm-s1-go2-contact-evidence-20261024)、[R10](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/tm-s1-go2-soft-landing-r10)、[至 W44](https://github.com/kaiwen123-yang/MCP-RL/blob/4b8115ea0ce5274e3b6edab911321deeab765ef3/docs/S1_HISTORY_REVIEW_20261122.md) | 初期自由整机 85 次中 14 次成功。软着陆 R10 的 12 次开发中 3 次初始化失败、9 次物理积分、无完整成功。R12 的 W38–44 双流共 14 个终评均未达标，W43 能留在场内却未完成穿带 | 区分初始化失败、数值错误、物理失稳、停滞、材料暴露和任务达成。W44 双流共享祖先 |
| [W52](https://github.com/kaiwen123-yang/MCP-RL/blob/4b8115ea0ce5274e3b6edab911321deeab765ef3/docs/S1_W52_STABILITY_PLAN.md)、[W56 资格](https://github.com/kaiwen123-yang/MCP-RL/blob/4b8115ea0ce5274e3b6edab911321deeab765ef3/results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w56/phase.json) | W45–54 逐项排查了接触时钟、摆动轨迹、支撑丢失和优化不可行。W56 r60 两个指定初态在 466.054 与 469.820 秒完成十次往返，随后驻停到 600 秒 | 保留原版 E600 作为资格基准。新控制器须另验。总时长包括驻停 |
| [W62](https://github.com/kaiwen123-yang/MCP-RL/blob/4b8115ea0ce5274e3b6edab911321deeab765ef3/docs/S1_W62_REVIEW_20261203.md)、[W63](https://github.com/kaiwen123-yang/MCP-RL/blob/4b8115ea0ce5274e3b6edab911321deeab765ef3/docs/S1_W63_NATIVE_REVIEW_20261210.md) | W59 的 24 个窗口均能回家，288 个配对目标只满足 44 个。W62 原路线资格 136/136，但 90 条学习曲线都在 Mode 0。W63 的 16 父四臂中固定各 15/16，MPPI 各 0/16。返程初段 32 对均落后 | 逐步查承诺、实际落脚与后续覆盖。W63 的 P2 与新 P02 分开，历史 E3/F3 保持停发 |
| [P01](https://github.com/kaiwen123-yang/MCP-RL/blob/4b8115ea0ce5274e3b6edab911321deeab765ef3/docs/S1_P01_REVIEW_20261210.md)、[P02–03](https://github.com/kaiwen123-yang/MCP-RL/blob/4b8115ea0ce5274e3b6edab911321deeab765ef3/docs/research/20261212-p03/REVIEW.md) | P01 的 22 支走满，快速重载 8/8，保护 2/8。P02 L5U 16 条都回家，整回合旧印目标 0。P03 登记 648、阻断 81、实发 567，原判 472，按命令归属复核 432 | 低峰可能来自没踩到。分开统计复访、同址承重和整段路线，并列原判与诊断 |
| [P04](https://github.com/kaiwen123-yang/MCP-RL/blob/f3037f8b117ffa3550270de0cc8dd908e2146c4c/docs/research/20261212-p04/RESULTS.md)、[P05](https://github.com/kaiwen123-yang/MCP-RL/blob/4b8115ea0ce5274e3b6edab911321deeab765ef3/results/terrain_memory/p05/README.md) | 每拍清斜坡在受控组从 4/16 到 16/16。P05 有 2 个父未进场，登记 288、实发 280、通过 276。前两次交接 560/560，仍有后期失稳 | 早期接住载荷与持续维持支撑分别检验 |
| [P06J](https://github.com/kaiwen123-yang/MCP-RL/blob/7df1a3b0a834a7d1aec3881db4fbbd9bd3f91e96/results/terrain_memory/p06j/FINAL.md)、[P06 时钟](https://github.com/kaiwen123-yang/MCP-RL/blob/4b8115ea0ce5274e3b6edab911321deeab765ef3/results/terrain_memory/p06/night/coupling.md) | 对 34 条选定轨迹复算，404 次确认中 397 次旧脚局部峰在首次实际减速后 40 ms 内，承重确认中位 120 ms。另有观察不足或未确认的 13 次 | 在旧脚负担形成前验证可控性。按父聚类，时间窗不是独立实验 |
| [P07 终局](https://github.com/kaiwen123-yang/MCP-RL/blob/0614649840aa9d761ded643a6b1abce4eb9e6fea/results/terrain_memory/p07/final/README.md)、[P08 设计](https://github.com/kaiwen123-yang/MCP-RL/blob/0614649840aa9d761ded643a6b1abce4eb9e6fea/docs/research/20261215-p08/DESIGN.md) | 刚地 coupled 三面板 5,103/5,760，失利含 379 跌倒。原生门 126/126 选择等待。预测的 332 组风险标签均无组内差异。双向 8 父仅 3 个两种停令均降低首十次最坏冲量 | 先做含同动作复本的干预，记录决策、指令和反力首差、风险发生时间、首四/十次及整段。只有固定对照确有选择空间，才扩大学习 |

长期线沿用[地形记忆目标](https://github.com/kaiwen123-yang/MCP-RL/blob/4b8115ea0ce5274e3b6edab911321deeab765ef3/docs/TERRAIN_MEMORY_PLAN.md)。首访加载与再访动作要有明确位置对应、真实非零时间间隔、可观测且只来自过去的历史。先在同高度、同龄和同动作范围下测历史有无决策增量，再检验长期滑移、形变或损伤与路线价值。刚地外载与短停实验支持中期交接问题，尚不能证明跨回合材料记忆。

## 全量可达 Git 对象及 Release 核查

用 git ls-remote --heads --tags 冻结 17 个分支和 291 个标签，在已有本地对象库间只读共享，逐一核对全部 132,958 个可达对象的类型、长度及含 Git 对象头的内容 SHA-1，零缺失、零不一致。包括 10,847 个提交、86,359 个树、35,752 个内容对象。内容对象共 19,368,373,170 字节，未检出 Git LFS 指针。按本地提交日期统计，10 月 310、11 月 4,231、12 月 6,306。根提交为 [5e5da1f20dc3](https://github.com/kaiwen123-yang/MCP-RL/commit/5e5da1f20dc30a0cd25c5c7e1f2f4a764ffee018)。

通过 GitHub API 每页 50 批读完 6 页 [Release](https://github.com/kaiwen123-yang/MCP-RL/releases)。两批各满 1,000 个附件，另查每批第 1,001 项起的页面，均为空。每批有对应标签。共 291 批，含 2 批预发布，42,622 个唯一资产 ID，3,868,505,180,809 字节，全部状态 uploaded 且含格式正确的 SHA-256，按摘要去重为 40,464 种。12 月 14 日 16:14 记录的 42,155 项与当前同 ID 元数据全部一致。新增 467 项对应 S6 的 34 次补评分、19 次补测和 1 次延迟测试，以及 P07 的 413 个分片。与[P07 原件清单](https://github.com/kaiwen123-yang/MCP-RL/blob/0614649840aa9d761ded643a6b1abce4eb9e6fea/results/terrain_memory/p07/final/assets.csv)逐项核对资产 ID、批次、名称、状态、长度和摘要，无差异。

| 标签组 | Release | 附件 | 字节 |
|---|---:|---:|---:|
| 其余早期等 | 22 | 1,001 | 74,468,839,660 |
| 含 r12 | 104 | 31,726 | 1,074,312,590,380 |
| w62 | 5 | 4,276 | 1,528,048,310,734 |
| w63 或 s1-w63 | 9 | 3,442 | 721,534,225,315 |
| p01 | 1 | 26 | 5,882,900,480 |
| p02 | 19 | 931 | 99,159,808,000 |
| p03 | 57 | 185 | 64,471,183,360 |
| p04 发布器，含后续 P05–P07 | 74 | 1,035 | 300,627,322,880 |

逐对象读取校验不等于逐行人工审阅。研究判断来自原阶段记录、既有逐项复核、部分控制实现和终局报告。Release 核对限于 GitHub 线上元数据，未下载约 3.87 TB 重算原件摘要，未逐一解包全部轨迹或观看全部录像。相同摘要、存在标签或成功发布均不足以据此删除服务器训练依赖。

## 远端分支入口

main 截止 P03 交接。P07 需同时查看联合控制、策略和综合结案三个分支。只看单一分支会漏掉方法或最新证据。

| 远端分支及固定树 | 提交前缀 | 提交日期 |
|---|---|---|
| [codex/go2-frozen-long-task](https://github.com/kaiwen123-yang/MCP-RL/tree/f429a48c555b16802ec4169d8e0a7e11182d84a1) | f429a48c555b | 2026-10-21 |
| [codex/r11-material-continuation](https://github.com/kaiwen123-yang/MCP-RL/tree/25947cfae9b2a48a872327bb63e9b36f76fe2dac) | 25947cfae9b2 | 2026-10-29 |
| [codex/s1-contact-transition](https://github.com/kaiwen123-yang/MCP-RL/tree/111d082203f8ea757143becdf0850b30230f543a) | 111d082203f8 | 2026-10-26 |
| [codex/s1-go2-soft-landing-r10](https://github.com/kaiwen123-yang/MCP-RL/tree/399c90da8ada08df3d7a36268ae00825bcc46afc) | 399c90da8ada | 2026-10-28 |
| [codex/s1-go2-wb-baseline](https://github.com/kaiwen123-yang/MCP-RL/tree/ea20fae8ad48c20772fc82f660dcefd4f0fb3867) | ea20fae8ad48 | 2026-10-26 |
| [codex/w61-learning](https://github.com/kaiwen123-yang/MCP-RL/tree/414d26bb6a1ff7e3abf2b151362590a7969ddeae) | 414d26bb6a1f | 2026-11-28 |
| [codex/w62-critical-pair-admission](https://github.com/kaiwen123-yang/MCP-RL/tree/2d3e16143c2efcf99c9892f6f062fcc366d195d0) | 2d3e16143c2e | 2026-12-01 |
| [codex/w62-gpu-projection](https://github.com/kaiwen123-yang/MCP-RL/tree/86faf4e3c01545b6d70e6a34f07811634ba02655) | 86faf4e3c015 | 2026-12-01 |
| [main](https://github.com/kaiwen123-yang/MCP-RL/tree/0f06a13c0171b680b2acfb5aa6b43d3c80d48aab) | 0f06a13c0171 | 2026-12-12 |
| [p03-r2-20261212](https://github.com/kaiwen123-yang/MCP-RL/tree/cbd395d8dc83464fbbd9192b71e611ebc03f86f1) | cbd395d8dc83 | 2026-12-12 |
| [p04-dev-20261212](https://github.com/kaiwen123-yang/MCP-RL/tree/f3037f8b117ffa3550270de0cc8dd908e2146c4c) | f3037f8b117f | 2026-12-13 |
| [p05-scale-20261213](https://github.com/kaiwen123-yang/MCP-RL/tree/990aad400ca617bb165b79dcc3173b13a193dedc) | 990aad400ca6 | 2026-12-13 |
| [p06-joint-20261213](https://github.com/kaiwen123-yang/MCP-RL/tree/7df1a3b0a834a7d1aec3881db4fbbd9bd3f91e96) | 7df1a3b0a834 | 2026-12-14 |
| [p06-scale-20261213](https://github.com/kaiwen123-yang/MCP-RL/tree/4b8115ea0ce5274e3b6edab911321deeab765ef3) | 4b8115ea0ce5 | 2026-12-14 |
| [p07-joint-20261214](https://github.com/kaiwen123-yang/MCP-RL/tree/2650fbf5e2e39c16f639a00fd092cb514fa710d4) | 2650fbf5e2e3 | 2026-12-14 |
| [p07-ppo-20261214](https://github.com/kaiwen123-yang/MCP-RL/tree/f090d07235f8e9d9ab5ccef8a5b16ba5bc4c3f66) | f090d07235f8 | 2026-12-14 |
| [p07-scale-20261214](https://github.com/kaiwen123-yang/MCP-RL/tree/0614649840aa9d761ded643a6b1abce4eb9e6fea) | 0614649840aa | 2026-12-15 |
