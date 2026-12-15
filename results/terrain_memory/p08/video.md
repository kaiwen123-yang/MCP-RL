# P07 的五段录像与 500 Hz 记录交叉复查

证据取自 [061464984 的 review](https://github.com/kaiwen123-yang/MCP-RL/tree/0614649840aa9d761ded643a6b1abce4eb9e6fea/results/terrain_memory/p07/review) 及 [cause](https://github.com/kaiwen123-yang/MCP-RL/tree/0614649840aa9d761ded643a6b1abce4eb9e6fea/results/terrain_memory/p07/cause)。本次重新计算了五个 MP4 的 SHA-256，与 manifest 对应值一致。每段全程可解码 300 帧，12 秒、25 fps、1440 × 954，无音轨。逐段查看了下述关键时段的画面并与 CSV 对照。录像由 D57 刚地仿真状态离线投影，左右训练种子不同。录像能核对先后次序，单个 2 ms 事件与三维姿态分解需读日志。下文时刻为片内标注的仿真时刻，播放时间戳通常较它早一帧。足力条展示最近 40 ms 各足的峰值，不宜按同一时刻相加。

## 从侧视前倾到横滚失稳

| 场景与训练种子 | 画面和日志对照 | 对干预的约束 |
|---|---|---|
| [379 立即转向](https://github.com/kaiwen123-yang/MCP-RL/blob/0614649840aa9d761ded643a6b1abce4eb9e6fea/results/terrain_memory/p07/review/video/01-fall-now-379.mp4)，7911 对 7912 | 6.00 s 放行。7.32 s 左侧倾角仍仅 1.6°，小于右侧 3.8°，但左侧已在 7.18 s 出现前足力臂缩短 20 mm 的信号。8.64 s 左侧两后足悬空，倾角 33.4°，右侧仅 2.7°。8.96 s 右后足峰值又出现 31 N，9.08 s 仍跌倒。 | 单次重新触地不能证明支撑恢复。持续卸载是满足过 200 ms 条件，之后仍可能有碰地。应看恢复后是否重新完成多次有序交接。 |
| [352 放行后直行](https://github.com/kaiwen123-yang/MCP-RL/blob/0614649840aa9d761ded643a6b1abce4eb9e6fea/results/terrain_memory/p07/review/video/02-fall-straight-352.mp4)，7914 对 7912 | 5.74 s 放行，9.48 s 后脚抬起，倾角 14.7°，9.80 s 升到 32.7°，10.16 s 到 47.9°，10.36 s 终止。对照继续迈步。 | 取消第二次转弯仍可失稳。此组保留停前转弯及复合扰动。 |
| [357 延后转向](https://github.com/kaiwen123-yang/MCP-RL/blob/0614649840aa9d761ded643a6b1abce4eb9e6fea/results/terrain_memory/p07/review/video/03-fall-lag30-357.mp4)，7913 对 7912 | 5.34 s 放行，8.12 与 8.48 s 左侧倾角分别 31.7°、31.6°，水平速度从 0.1622 降至 0.0875 m/s，两后足均无有效承重。9.12 s 倾角升到 43.8°，9.46 s 终止。 | 短期角度停止增加可能只是双前足支撑阶段。需联合检查质心相对支撑位置、后足载荷和横滚。 |

三段的失败侧首秒均完成 4 次有序换支。按 [falls.csv](https://github.com/kaiwen123-yang/MCP-RL/blob/0614649840aa9d761ded643a6b1abce4eb9e6fea/results/terrain_memory/p07/review/falls.csv) 的 final_pitch 与 final_roll，终止时俯仰分别为 18.30°、16.73°、20.36°，横滚分别为 +69.43°、−68.41°、+67.63°。三例均先前倾，终段以横滚为主。若局部改膝、前移足点后前部承载改善，仍应检验是否向一侧转移负担。

**新的交叉计数。** 仅在 [744 条复合工况严格通过记录](https://github.com/kaiwen123-yang/MCP-RL/blob/0614649840aa9d761ded643a6b1abce4eb9e6fea/results/terrain_memory/p07/review/combo-success.csv)内，按 front_80_ms、gap400_ms、rear_below1_ms 三列均非空取交集，得 62 条。其中 46 条终点倾角大于 15°，16 条未超 15°。其余 682 条中仅 1 条终点大于 15°。极端例 7913-lag30-338 在 12 秒时为 67.19°，仍满足原判。此交集使用整个观察期，既未限定先后也未消除种子和工况相关性。它适合给额外随访挑选反例，不能当作在线预测能力。应逐个保留 12 秒结论，另外报告至 16 秒的生存和重获持续后足支撑情况。

## 看起来都刹住了，失败来源却不同

| 场景 | 500 Hz 记录与画面 | 实验要区分什么 |
|---|---|---|
| [94](https://github.com/kaiwen123-yang/MCP-RL/blob/0614649840aa9d761ded643a6b1abce4eb9e6fea/results/terrain_memory/p07/review/video/04-stop-now-94.mp4)，7911 对 7913 | 3.78 s 停令。左侧在画面 3.96 s 和 4.04 s 分别只有 0.0198、0.0278 m/s。两帧之间 3.990–4.012 s 有 12 个超速点，3.998 s 达 0.07467 m/s。整机质心窗口峰值 0.06639 m/s。 | 质心也在移动，需抑制横向动量反向。最近的大接触峰在停后约 219.8 ms，晚于首次越线 210 ms。 |
| [95](https://github.com/kaiwen123-yang/MCP-RL/blob/0614649840aa9d761ded643a6b1abce4eb9e6fea/results/terrain_memory/p07/review/video/05-stop-now-95.mp4)，7915 对 7912 | 3.90 s 停令。4.08 s 左侧 0.0346 m/s，4.16 s 已至 0.0147 m/s。仅 4.112、4.114 s 两点超线。500 Hz 峰为 0.05140 m/s，50 Hz 峰仅 0.03629 m/s。质心窗口峰 0.04459 m/s，躯干峰值时转动投影 +0.00816 m/s。 | 此例只看质心会遗漏躯干瞬态。应在维持原判的同时，检查姿态修正是否损害质心稳定。 |

按 [cause/brake/cases.csv](https://github.com/kaiwen123-yang/MCP-RL/blob/0614649840aa9d761ded643a6b1abce4eb9e6fea/results/terrain_memory/p07/cause/brake/cases.csv) 逐行交叉 speed50_over 和 com_over，得到下表。按 stops.csv 复查，全部 60 条低频漏报都集中在 126 条第 200 ms 合格后又越线的记录。55 条仅躯干越线中有 42 条会被 50 Hz 漏掉，166 条质心也越线中仍有 18 条会漏掉。

| 在 221 条短停失败中 | 质心越线 | 质心合格 | 总计 |
|---|---:|---:|---:|
| 50 Hz 躯干可检出 | 148 | 13 | 161 |
| 50 Hz 躯干漏报 | 18 | 42 | 60 |

高频记录因此需要同时服务两个目的。一是检验实际质心制动，二是区分足底冲击与躯干转动引起的短暂测点运动。沿用 0.4 s 停令、末 101 个 500 Hz 端点、0.05 m/s 的原判。干预的净收益还需在未挑选起点上读出救回和损伤两端，扣除同动作复本自然分歧。P07 的五段录像只覆盖独立刚地策略，无法证明原生 MPC–WBC、门策略或预测器的闭环收益。
