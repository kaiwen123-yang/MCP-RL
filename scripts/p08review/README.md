# P08 已封存轨迹的分析与回放

[结论和视频](../../results/terrain_memory/p08/iros_review/README.md) · [原件清单](../../results/terrain_memory/p08/iros_review/evidence/sources.csv) · [P09 设计](../../docs/research/20261216-p09/README.md)

## 有什么可以直接用

- 已提交的派生表、证据说明、图和 MP4 不依赖训练环境。完整检出后，浏览器打开 `results/terrain_memory/p08/iros_review/index.html`。离线观看无需服务器。GitHub 页面直接用 Markdown 中的视频链接。影片均为已保存模拟数据的运动学回放，无音轨，合计 6,600 帧。校验值见 [videos.json](../../results/terrain_memory/p08/iros_review/evidence/videos.json)。
- 在仓库根目录执行 `python scripts/p08review/verify.py`，需要 OpenCV，复核分母、迁移、分叉、链接及每帧可解码性。首次制作或重新编码后用 `--write-manifest` 生成新校验值。不同平台的渲染字节可能不同，禁止因此修改物理结果。
- 原始数据按 676 份发布回执索引。示例为 [8014 peak now](https://github.com/kaiwen123-yang/MCP-RL/releases/download/p04-dev-cb4921852235/P04-dev-P8-e-peak-8014-now-0000.tar)、[7914 分叉第 15 块](https://github.com/kaiwen123-yang/MCP-RL/releases/download/p04-dev-569d3f8ca149/P04-dev-P8-r-15-0000.tar)、[九队列末报告](https://github.com/kaiwen123-yang/MCP-RL/releases/download/p04-dev-0a2ca64c33fc/P04-dev-P8-closed-report-0000.tar)。动力学另计。回执索引的哈希是当时发布记录，本次未重新下载全仓原包。

## 从保留的 D57 工作树复算

原始 SSH 源路径、只读命令、CPU 亲和和解释器集中见 [pull.py](pull.py)。本次通过 SSH 单流读取，服务器只解压记录、截取数组、执行轻量统计并向标准输出写入压缩数据，禁用 GPU、字节码写入和多线程数学库。使用空闲 I/O 调度与低优先级。没有在 D57 调用 Codex、启动新仿真或修改训练环境。以下命令只适合保有原冻结树的环境。重新使用前核对路径与单核绑定不冲突。完整原件若已回收，可按索引下载需要的包校验后单独还原相对路径，脚本不会自动下载。`proof.py` 还依赖原 W61 台账。

以本机工作目录、结果目录、模型 XML 和本地网格目录作为下列参数。脚本只把临时统计缓存写入指定的本地目录。第二个参数给 `collect.py` 时还会刷新签收时间和原始包清单，通常复算表格时省略。训练种子及世界选择固定，缓存仅用于同一批源数据。

```powershell
$review = "results/terrain_memory/p08/iros_review"
python scripts/p08review/collect.py $cache
python scripts/p08review/tables.py $cache "$review/evidence"
python scripts/p08review/figure.py $cache $review
python scripts/p08review/replay.py $cache "$review/video" $xml $assets
python scripts/p08review/verify.py --write-manifest
```

本次用 Windows Python 3.12.10、NumPy 2.4.5、pandas 3.0.3、Matplotlib 3.10.9、MuJoCo 3.3.7、Pillow 12.2.0、imageio-ffmpeg 0.8.2、OpenCV 4.13.0 和微软雅黑。渲染依赖本地 OpenGL 和同一 Go2 网格。`G1-project-go2.xml` 的 SHA256 固定为 `31bb3a501d6bbf0e282088317cbda94cf6426f5b651a9cfa82320eaf951c446a`，仅替换本地资源路径与地面网格线颜色。`mj_fwdPosition` 只更新已记录位置的几何，不调用 `mj_step`，不重新积分，也不从画面推断足力。时钟为 500 Hz 反馈端点与 50 Hz 姿态，画面第 i 帧显示第 i 次决策完成后的状态，i 从 1 起。零基终止索引 first 的终止时刻为 (first+1)×0.02 秒。超过该时刻该侧冻结。8–10 段使用原动作的已测前缀填回分叉前归档的零填充位置。图例和视频标注只作显示，亮度超过 100 N 的值不再加亮。

## 分析链和字段

| 文件 | 检查与输出 |
|---|---|
| [lines.py](lines.py)、[proof.py](proof.py) | 原九队列摘要、学习曲线、预测、动力学与原 10 队列及附加发布证据。每份学习记录检查更新 1 到 512 的连续性。 |
| [extract.py](extract.py)、[forces.py](forces.py) | 依据 `first` 截止，重算 101 点与 11 点停稳、达速、姿态、首次报警和连续承重。后腿连续低载为合力 < 1 N 达 100 点，重承重 ≥ 14.917486248 N 达 21 点。倾角由躯干 z 轴与重力反方向夹角计算，报警为 >15° 连续 3 帧。 |
| [analysis.py](analysis.py)、[tables.py](tables.py) | 以种子、面板、世界对齐，核验初始参数、训练计划、优化和物理步数、指令矩阵、实际首状态及原判。`by_*` 仅互斥分类，`all_panels` 含有交集的原标志。`transitions` 行为 coupled，列为 peak。`pairs` 差值统一为 peak 减 coupled。姿态为度、速率 m/s、力 N、机械功 J。`post_switch_at` 是首个确认的零基 500 Hz 索引，毫秒数为 2 × (索引+1)。`discount` 为同一轨迹上 10 个动作的均值版减最大值版连续项的均值。 |
| [shadow.py](shadow.py)、[menu.py](menu.py) | 在已经完成的分叉中仅用控制生效前 200 个反馈点选一次，原始臂第一列 64 个世界提供前缀，未到达保留原结果。`alarm` 缺少正例或负例的 AUROC 留空。`forks` 的 `base`、`track`、`selected` 为 12 秒严格且 16 秒存活，`same_count_random` 为同块同额随机的精确期望。没有新的闭环试验。 |
| [tail.py](tail.py) | +400 ms 分叉的 12–16 秒投影位移。延长段目标角速度为零，使用指令积分的固定方向。只有完整跑满 16 秒才计算延长段进度，未跑满计入终点失败。 |
| [fork_replay.py](fork_replay.py)、[replay.py](replay.py)、[figure.py](figure.py) | 同步重建与图表。可向 `replay.py` 添加 `01` 或 `08` 等编号只渲染相应段。 |

所有试验是仿真。R、阈值、事后选择上界和尾段要求均为开发诊断。不要把这些结果回填原实验、当作已经训练的新策略或独立的外检。
