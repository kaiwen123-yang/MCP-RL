# 视频与原日志联合复核

审查日期2026-12-03（上海），源提交`0d796efd9564fd4a23cf747a69b543e09e376116`。本次实际检视15个视频的331个采样帧、26张接触表；采样覆盖全窗和关键source/release/reload/停止邻域。不是逐帧观看全部影片，也没有重跑机器人生成演示。

9个单独MP4核对完整size/SHA；6个F视频从已发布ZIP按Range读取，核成员CRC并记录SHA，整包SHA仅引原发布回执。取样原件身份见[original_retrievals.json](original_retrievals.json)，每帧序号/PTS/物理时刻见[video_manifest.json](video_manifest.json)。接触表保留真实画面，没有生成或改写机器人行为。

## 可见行为与日志判读

| 组 | 画面可见事实 | 必须由日志补充的解释 |
|---|---|---|
| C0 A/B E600 | 反复走向、穿越蓝色材料区，转向返回，末段家位置保持；抽样帧未见持续倒地 | 实际运动约362/365s、路径约60.45/60.42m；600s是完整窗口，不是连续迈步；是否接触/滑移由日志判定 |
| E-exec 6201 B E600 | 路线与名义底座相近，后段保持 | 冻结部署曲线Mode0、原资格通过不等于记忆策略获益 |
| D base load B | 走到材料区附近/之上后影片于约9.614s结束 | 原QP可行但迭代未收敛；不能见影片结束就判摔倒 |
| D ESO/phase load B | 继续完成30s路线，动作与base短片有差异 | 跟踪/共同路径功改善伴随20ms峰力P95约207–208N，30fps无法直接测20ms峰值 |
| D base delay A | 约2.7–3.15s末段姿态/足端运动变化、尚未到材料区便结束 | 该例原QP硬不可行，不能归因软土容量；全D分类见原原因矩阵 |
| legacy fixed-B0与E-exec A recovered U1 | 两者均有多次往返，宏观路线相似 | 指定事件分别8.325s/232.204mm²与8.6878s/0.0431mm²；宏观路线相似不等于同格有效承载相似 |
| F final00 independent/joint | 16s近景都保持行走，无明显整段跌倒 | 两者task_unmet是机制未达，不能误判基础步行失败 |
| F final01 independent/joint | 均可见持续步态、近景大体相似 | 都有二值成功，但部分交叠极小；画面未显示世界目标区域 |
| F final05 independent/joint | 两侧粗步态相近、完整16s执行 | 唯一joint新增成功仅0.28923mm²交叠，机械功/滑移反而略差；视频不足辨别这一几何量 |

F视频从query起算，PTS=0对应物理6s；本表接触表逐帧标注两种时钟。旧长视频大多从物理0开始。某些源/释放事件相隔仅几毫秒，可能映射到同一30fps帧，不能据此声称视频直接看到了完整恢复过程。

## 每部视频的来源和接触表

| 视频 | 帧/片长 | 原件 | 已检视接触表 |
|---|---|---|---|
| `w62-E-93c793039076-w62-e-final-e-exec-s6201-v032-a-recovered-u1-full` | 25帧 / 288.03s | [原件](https://github.com/kaiwen123-yang/MCP-RL/releases/download/w62-research-004/w62-E-93c793039076-w62-e-final-e-exec-s6201-v032-a-recovered-u1-full.mp4) | [1](storyboards/w62-E-93c793039076-w62-e-final-e-exec-s6201-v032-a-recovered-u1-full-sheet-01.jpg) · [2](storyboards/w62-E-93c793039076-w62-e-final-e-exec-s6201-v032-a-recovered-u1-full-sheet-02.jpg) |
| `w62-E-93c793039076-w62-e-final-e-exec-s6201-v032-b-e600-nominal-full` | 30帧 / 600.03s | [原件](https://github.com/kaiwen123-yang/MCP-RL/releases/download/w62-research-005/w62-E-93c793039076-w62-e-final-e-exec-s6201-v032-b-e600-nominal-full.mp4) | [1](storyboards/w62-E-93c793039076-w62-e-final-e-exec-s6201-v032-b-e600-nominal-full-sheet-01.jpg) · [2](storyboards/w62-E-93c793039076-w62-e-final-e-exec-s6201-v032-b-e600-nominal-full-sheet-02.jpg) |
| `w62-E-93c793039076-w62-e-final-fixed-b0-s6201-v000-a-recovered-u1-full` | 26帧 / 288.03s | [原件](https://github.com/kaiwen123-yang/MCP-RL/releases/download/w62-research/w62-E-93c793039076-w62-e-final-fixed-b0-s6201-v000-a-recovered-u1-full.mp4) | [1](storyboards/w62-E-93c793039076-w62-e-final-fixed-b0-s6201-v000-a-recovered-u1-full-sheet-01.jpg) · [2](storyboards/w62-E-93c793039076-w62-e-final-fixed-b0-s6201-v000-a-recovered-u1-full-sheet-02.jpg) |
| `w62-c0-d80f11c159-a-e600-full` | 30帧 / 600.03s | [原件](https://github.com/kaiwen123-yang/MCP-RL/releases/download/w62-research/w62-c0-d80f11c159-a-e600-full.mp4) | [1](storyboards/w62-c0-d80f11c159-a-e600-full-sheet-01.jpg) · [2](storyboards/w62-c0-d80f11c159-a-e600-full-sheet-02.jpg) |
| `w62-c0-d80f11c159-b-e600-full` | 30帧 / 600.03s | [原件](https://github.com/kaiwen123-yang/MCP-RL/releases/download/w62-research/w62-c0-d80f11c159-b-e600-full.mp4) | [1](storyboards/w62-c0-d80f11c159-b-e600-full-sheet-01.jpg) · [2](storyboards/w62-c0-d80f11c159-b-e600-full-sheet-02.jpg) |
| `w62-d-base-delay-bias-c15c774e77-a-e30-full` | 16帧 / 3.20s | [原件](https://github.com/kaiwen123-yang/MCP-RL/releases/download/w62-research/w62-d-base-delay-bias-c15c774e77-a-e30-full.mp4) | [1](storyboards/w62-d-base-delay-bias-c15c774e77-a-e30-full-sheet-01.jpg) |
| `w62-d-base-load-c15c774e77-b-e30-full` | 16帧 / 9.67s | [原件](https://github.com/kaiwen123-yang/MCP-RL/releases/download/w62-research/w62-d-base-load-c15c774e77-b-e30-full.mp4) | [1](storyboards/w62-d-base-load-c15c774e77-b-e30-full-sheet-01.jpg) |
| `w62-d-eso-load-c15c774e77-b-e30-full` | 16帧 / 30.03s | [原件](https://github.com/kaiwen123-yang/MCP-RL/releases/download/w62-research/w62-d-eso-load-c15c774e77-b-e30-full.mp4) | [1](storyboards/w62-d-eso-load-c15c774e77-b-e30-full-sheet-01.jpg) |
| `w62-d-phase-load-c15c774e77-b-e30-full` | 16帧 / 30.03s | [原件](https://github.com/kaiwen123-yang/MCP-RL/releases/download/w62-research/w62-d-phase-load-c15c774e77-b-e30-full.mp4) | [1](storyboards/w62-d-phase-load-c15c774e77-b-e30-full-sheet-01.jpg) |
| `w62-f16-v4-final-independent-6281-00` | 17帧 / 16.00s | [原件](https://github.com/kaiwen123-yang/MCP-RL/releases/download/w62-research-002/w62-f16-v4-final-independent-6281-00-originals-001.zip) | [1](storyboards/w62-f16-v4-final-independent-6281-00-sheet-01.jpg) · [2](storyboards/w62-f16-v4-final-independent-6281-00-sheet-02.jpg) |
| `w62-f16-v4-final-independent-6281-01` | 23帧 / 16.00s | [原件](https://github.com/kaiwen123-yang/MCP-RL/releases/download/w62-research-002/w62-f16-v4-final-independent-6281-01-originals-001.zip) | [1](storyboards/w62-f16-v4-final-independent-6281-01-sheet-01.jpg) · [2](storyboards/w62-f16-v4-final-independent-6281-01-sheet-02.jpg) |
| `w62-f16-v4-final-independent-6281-05` | 23帧 / 16.00s | [原件](https://github.com/kaiwen123-yang/MCP-RL/releases/download/w62-research-002/w62-f16-v4-final-independent-6281-05-originals-001.zip) | [1](storyboards/w62-f16-v4-final-independent-6281-05-sheet-01.jpg) · [2](storyboards/w62-f16-v4-final-independent-6281-05-sheet-02.jpg) |
| `w62-f16-v4-final-simultaneous-6281-00` | 17帧 / 16.00s | [原件](https://github.com/kaiwen123-yang/MCP-RL/releases/download/w62-research-002/w62-f16-v4-final-simultaneous-6281-00-originals-001.zip) | [1](storyboards/w62-f16-v4-final-simultaneous-6281-00-sheet-01.jpg) · [2](storyboards/w62-f16-v4-final-simultaneous-6281-00-sheet-02.jpg) |
| `w62-f16-v4-final-simultaneous-6281-01` | 23帧 / 16.00s | [原件](https://github.com/kaiwen123-yang/MCP-RL/releases/download/w62-research-002/w62-f16-v4-final-simultaneous-6281-01-originals-001.zip) | [1](storyboards/w62-f16-v4-final-simultaneous-6281-01-sheet-01.jpg) · [2](storyboards/w62-f16-v4-final-simultaneous-6281-01-sheet-02.jpg) |
| `w62-f16-v4-final-simultaneous-6281-05` | 23帧 / 16.00s | [原件](https://github.com/kaiwen123-yang/MCP-RL/releases/download/w62-research-002/w62-f16-v4-final-simultaneous-6281-05-originals-001.zip) | [1](storyboards/w62-f16-v4-final-simultaneous-6281-05-sheet-01.jpg) · [2](storyboards/w62-f16-v4-final-simultaneous-6281-05-sheet-02.jpg) |

## W63 视频记录改进

全程global镜头与follow镜头并存；叠加固定世界源足印/目标区域、实际/计划足印、模式与C是否影响动作、source/release/reload时刻、观测与应用时刻。原5kHz足力/关节日志保留，视频只是其同步视图。物理槽释放后重放渲染，编码不计新增物理样本。失败影片保留真实终点，不接拼后续成功段，也不以姿态外观替代数值故障分类。
