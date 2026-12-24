# MCP-D57-1224B 核验历史分卷、重复检出与日志恢复

2026-12-24 · 北京时间

本轮单独处理历史输出。保留当前 P14 目录、训练输入、轨迹、模型、继续训练所需检查点与失败记录。对 W57 的 E300 和 E600，材料分段仍由 W59 对齐监督使用，维持原位。W63 抽查的已整理分卷有部分成员不在原路径，未据此移除剩余数组。

### 原始分卷和恢复

P02 对照卷内成员表逐卷重建可复原的 TAR，W57 按原成员顺序及压缩参数重建 ZIP，核对整卷摘要和逐文件内容。P02 只取全部进程零退出、分母完整的查询后段，保留科学门槛未通过的记录、原因、前缀和轨迹。历史 P04 的接近段与支撑段逐任务核对签收、发布证明、GitHub 资产与成员表。保留技术失败和未完成案例。

| 索引 | 文件数 | 原卷数 | 字节数 |
|---|---:|---:|---:|
| query02.csv.gz | 2013 | 114 | 3219112940 |
| plans57.csv.gz | 45575 | 2 | 1073700731 |
| prefix10to13.csv.gz | 18773 | 565 | 19569989362 |

见[本轮索引](https://github.com/kaiwen123-yang/MCP-RL/releases/tag/d57-cold-20261224)和[分卷恢复程序](https://github.com/kaiwen123-yang/MCP-RL/releases/download/d57-archive-20261224/restore_segments.py)。新索引逐件完整回读。用近期 GitHub CLI 和 Python，在空目录执行 `python restore_segments.py query02.csv.gz --prefix MCP-RL-p02x-0b8f599a9453/work/p02x/artifacts/L5U_narrow_fresh/630801-63091/query/ --out recovered --scratch .`。工具会核对原卷及所选文件的 SHA-256。回填前先检查对应工作树的版本。

### Git 与本地日志

常驻参考版本为 465c2db47fe13ffe6c8e6ec7339d74b87392fdcb。与 GitHub 结果树、Git 对象及保留副本逐项核验后，53 个旧工作树共收起 395214 个重复路径。核验各工作树的提交和原始差异均未改变。worktrees.csv 覆盖首批 52 个，另有 MCP-RL-w62，版本 a9562b44568902148df100bc9f26cb4a0c46f33e。完整投影清单及恢复工具与受控备份同存。可用 `python expand_git.py --list` 查询，使用 --restore --name 加工作树名恢复上一轮展开状态。

另将 19207 份已结束任务的历史日志、事件和旧备份溯源表从 21.47 GiB 压至 1.48 GiB。D57 本机全量还原校验通过。重跑相应历史分析前，在受控备份目录用 `python restore.py MCP-RL --list` 核对清单，再按 --prefix 与 --in-place 恢复。同盘备份不能代替独立介质。本次未运行研究实验。
