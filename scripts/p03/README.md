# P03-dev 现场续接

D57 运行根为 `/root/autodl-tmp/MCP-RL-p03-<提交前12位>`。各树用独立 detached HEAD，复用旧 Git 对象和只读环境。运行从操作者电脑 SSH 发出，使用 `CODEX_HOOK=0` 和原池 `/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool`，无整轮墙钟期限。所有科学结果均为开发范围。旧 E3、F3 保持暂停。

在 D57 一次读取本轮任务、物理时钟、有效计数与产物路径可执行

```bash
export CODEX_HOOK=0
cd /root/autodl-tmp/MCP-RL-p03-25606ab1a176
export PYTHONPATH="$PWD/scripts:$PWD/src"
work/envs/d57/bin/python -B -m p03.live
tmux -L p03dev ls
```

以池内 `jobs/<id>.json` 的运行树、命令、PID、启动时刻、槽位、退出码对照原始输出。已发但缺回执时先核对租约和原始结果。保持该身份唯一，不重跑旧物理尝试。未发的 E600 看各自 F01 的 E300 判定。以下根下路径均省略 `work/p03/`。

| 任务 | 冻结提交 | 记录 | 解释 |
|---|---|---|---|
| A01 | 17722c759943 | P03-dev-AB01/a | 3 步长 × 2 几何精度 × 2 相位 × 2 次重复，保留原始瞬峰 |
| A02 | f61fd474c3d0 | P03-dev-A02 | A01 结束后只读归因，缺条件单列 |
| B01 | a2533144c84f | P03-dev-AB01/b | 三组 TM02 单柱匹配高度和间隔 |
| B02 | 86eedac1d387 | P03-dev-B02 | 等高夹逼、两步长、两目标、33 个数值动作 |
| CD01 audit、CD02 audit | a2533144c84f、2f077b2c8539 | P03-dev-CD01、P03-dev-CD02-audit | 原件写入和目标列载荷来源 |
| CD01 run、CD02 run | c48eac517843、f61fd474c3d0 | P03-dev-CD01、P03-dev-CD02-run | 新共享前缀 8 份，闭合后再算载荷归属 |
| E01 | 3db40070633b | P03-dev-E01 | 关节历史预测，滚动窗非独立 |
| E02 | c48eac517843 | P03-dev-E02 | 刚性地面，四个独立训练，训练完成后各自独立评估 |
| E03 | f61fd474c3d0 | P03-dev-E03 | 原版陀螺与足端里程计，六组信息。用该版本 map_readout.py 复核 |
| OD01 | e5fc39d52c77 | P03-dev-OD01 | 固定的球脚滚动估计，先冻结再用真值评分 |
| E04 | edcf2e5c85fb | P03-dev-E04 | map_readout --rolling 更换 XY 配准，去图和时间对照从 E03 复用 |
| E05 | ef0d5af348f1 | P03-dev-E05-奖励臂-种子 | 128 轮检查点按同一批 384 个扰动与指令评分。首次运行属于发现阶段 |
| N01 | 692bc0d7dae3 | P03-dev-N01 | E05 straight-7311 每组第一相位，CPU 开环 50/100 次线搜索上限 |
| F01 | 3db40070633b | F01/portB、F01/biasguard | 原控制器各自运行在 MCP-RL-p03-f01-portB-49325d09fc67、MCP-RL-p03-f01-biasguard-56b10016f8de |
| F02、F04 | 17722c759943、f61fd474c3d0 | F02、F04 | 500 Hz 原生控制与 5 kHz 实测双足力。保留 F02 首次缺清单的技术退出 |
| F03 | 2f077b2c8539 | F03/parent-0 至 parent-3 | 3 动作 × 3 后继规则 × 模型与物理，四父共两组材料与种子 |
| settle-ppo、settle-gait | 25606ab1a176 | P03-dev-settle-ppo、P03-dev-settle-gait | 等各自前驱退出再占原池，有限分母配对 |
| evidence、extra | 8aedff230501、a0e5bb25c816 | evidence、P03-dev-extra | 原件在 D57 走官方学术加速，先查已上传，再核资产 ID、大小和摘要 |

`*.issued`、`live.json`、`progress.json`、`summary.json` 与池票据分别表明发放、运行和结果。交付成功单列 `*.verified.json`。如未通过回读，原始文件继续留在 D57。程序不改旧日志、不做回收。技术首发、配对分母、材料标定和路线资格分别记录在[每日工作日志](../../docs/S1_DAILY_WORKLOG.md)。
