# W61 复核证据目录

审查快照 `1fd85c6c64dcbca81076733ed79718b03ccd4fa5`；日期2026-11-30（上海）。[主审查](../../S1_W61_REVIEW_20261130.md)给出结论，[W62计划](../../S1_W62_RESEARCH_PLAN.md)给出下一轮工作。这些文件保存分析证据，不代表W62已启动。

## 导航

| 文件 | 用途 |
|---|---|
| [coverage.json](coverage.json)、[repository_inventory.tsv](repository_inventory.tsv) | 全仓目录/大小清单与实际审读层次；不宣称每字节都已语义审查 |
| [experiment_read_manifest.json](experiment_read_manifest.json) | 441个确定读取/解析的核心实验文件，更多A/B/C/D源码与专题见下项 |
| [experiments.md](experiments.md) | E逐头/最终评价、A材料/世界模型、F联合与并发详细审计 |
| [code.md](code.md) | A–F真实实现、B/C/D匹配结果、接口根因与源码定位 |
| [strategy.md](strategy.md) | 长期研究目标及不可重复认领的历史工作 |
| [literature.md](literature.md) | 十项相关论文/官方资料，逐项阅读范围、方法与迁移边界 |
| [experiment_counts.json](experiment_counts.json)、[recount.py](recount.py) | 以canonical训练版本和唯一终评ID复算数量 |
| [interruption_classification.json](interruption_classification.json) | 13个长回合中断的原始堆栈分类与身体高度 |
| [inverse_error_details.json](inverse_error_details.json) | 4个异常大载荷与1个极小载荷的原错误记录 |
| [e_failed_qp_feasibility.json](e_failed_qp_feasibility.json)、[verify_failed_qps.py](verify_failed_qps.py) | 七份原约束LP可行性，只读复算，不是OSQP或物理闭环复现 |
| [remote_evidence_manifest.json](remote_evidence_manifest.json)、[raw/](raw/) | 13个原件包的URL/member/CRC/SHA及本次所需的小原始成员 |
| [video_manifest.json](video_manifest.json)、[frames/](frames/) | 7个完整下载资产的size/SHA验证，11段视频的223帧、逐帧PTS及抽帧拼图 |
| [current-before-review.json](current-before-review.json) | 更新入口前滞后在W57/W58的current.json原文，保留为历史 |

`raw/`只包含审查需要的result/summary、solver/normal错误及七组小失败矩阵，不包含重复的大轨迹或视频包。三段E原MP4和四份F原ZIP的公开Release链接保存在视频账本；全部其他原件仍按运行receipt定位。

## 复算方法

从仓库根目录执行：

```bash
python docs/research/20261130-w61-review/recount.py
python docs/research/20261130-w61-review/verify_failed_qps.py
```

第一项只读已提交的W61训练/评价/F结果并更新本目录计数文件；第二项需要NumPy/SciPy，读取本目录原始P/A/q/l/u，以HiGHS找原硬约束可行见证，另写`e_failed_qp_feasibility_recomputed.json`。它不调用OSQP、不改控制器、不启动模拟器。原样本缺第八组完整矩阵，不能凭七组结果外推全部故障已修。

审计期间使用SciPy1.17.0；新本地复算不改变原运行身份。原ZIP以HTTP Range抽取的成员经zipfile CRC验证，并登记成员SHA；未完整下载的ZIP不宣称已核全包SHA。完整下载的7个视觉资产另外核了全文件size/SHA。

## 视觉结论和限制

E两段长视频抽帧显示往返和站立，机制是否同格/同次序仍以物理足印日志判断；18.814s中断例结束前直立与QP到限一致。F case0出现明显下降/前倾，case1在约1.12s短窗完成。三段E共52个指定帧；四份F中八段短视频全部171帧。抽帧不等于逐帧穷尽长视频，更不代表审查了全部历史Release视频。

## 证据层次

仓库事实、原件观察、只读代数复算、源码推断和下一轮假设分别标注。没有服务器实时检查、没有新训练/物理采样，也没有将文献平台的结果移植成S1已有能力。五个CRLF工作树差异与此次研究内容无关，未纳入提交。
