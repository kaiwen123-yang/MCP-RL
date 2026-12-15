# 证据范围与复算入口

[总报告](README.md) · [前一轮 588 条轨迹定义](../review/METHOD.md) · [分析代码](../../../../scripts/p07cause/)

## 分母和对照

沿用 [367 条后期跌倒](../review/falls.csv)、[221 条停稳失败](../review/stops.csv)及[配对清单](../review/pairs.csv)。输入取自刚地主批 coupled 六个种子、三种放行时序的第 512 轮权重。1,308 对后期跌倒、912 对短停均在相同世界编号与命令面板中核对初态、相位和指令。主批源为 [ed55f192dd8e](https://github.com/kaiwen123-yang/MCP-RL/tree/ed55f192dd8eeaf6d9caf0c5cb27817e32ec1a52)。

- **跨权重同指令。** 同一条失败先在其实际成功对照中取中位数，再跨失败轨迹汇总。载荷几何的分项、角度变化和有符号力矩变化用均值，时间点、单个窗口与受控输入探针用中位数。短停横向动量分项采用配对均值，详见[短停报告](brake/README.md)。
- **同权重改转向时序。** 只在有通过对照的 120 个失败位置统计。另取 72 个在延后 600 ms 转向与直行之间结局不同的场景，截取前 600 ms 的完全相同指令前缀。控制状态可有数值差异，已报告 600 ms 末端差异。此比较回答时序作用，不能估计训练权重效应。
- **同种子改训练目标。** 主批 72 个模型时序组合和另两组共 24 个已完成的补充面板用于[消融统计](factor/README.md)。在 319 个有合格对照的后期跌倒位置上另外读取实际力学记录，按同初态、同命令比较。不同目标会改变整段学习和闭环历史。
- **完全相同观测的策略干预。** 只改变指定输入或网络，计算下一个动作。短停额外计算同一状态的瞬时动力学，不积分也不反馈。严格区分压力点恒等分解、输入响应、静态时刻的接触求解和整段运动的反事实干预。

## 离线物理与复核

D57 仅通过本机 SSH 访问，远端 CODEX_HOOK=0，CUDA_VISIBLE_DEVICES 为空，数值库单线程，进程按 nice 15 和空闲 I/O 优先级执行。复合工况和交叉复算使用空闲的 24、26、28、30 号 CPU，消融统计使用 31，策略为 32–34，短停为 35–37。未修改或重启训练、W61、上传单例和原始数据。

1. 直接使用发布文件时，在项目根目录运行 `python -B scripts/p07cause/validate.py` 与 `python -B scripts/p07cause/brake_verify.py`。前者核对原始配对、可加分解、输入干预、负对照、冲量、静态响应与图表。后者检查短停的 27,025 行逐关节数据和时间。运行 `python -B scripts/p07cause/explorer.py` 可以重新生成离线页。不要关闭 Python 断言。
2. 完整原始复算依赖 D57 原始文件、原 XML 和部署环境 `MCP-RL-p04-ed55f192dd8e/work/envs/d57/bin/python`。需保留原始文件签收、检查点与源代码校验，并在空目录下按各模块的 CPU 亲和性要求运行，勿直接写入冻结工作树。部分脚本复用专属中间文件。首次复算应确认临时目录为空，避免沿用旧的中间值。
3. 将 [collect.py](../../../../scripts/p07cause/collect.py)、[com.c](../../../../scripts/p07cause/com.c)、[geometry.py](../../../../scripts/p07cause/geometry.py)、[sagittal.py](../../../../scripts/p07cause/sagittal.py)、[switch.py](../../../../scripts/p07cause/switch.py)、[verify_jac.py](../../../../scripts/p07cause/verify_jac.py) 和 [alternate.py](../../../../scripts/p07cause/alternate.py) 放在同一个独立目录。PYTHONPATH 包含上述部署根的 scripts。按列出顺序运行 Python 文件，collect 自动用系统 cc 编译 com.c，链接环境中 MuJoCo 3.2.3 动态库。com.c 仅调用运动学、质心及动量计算。输出五张基本表、switch.csv 和 same-seed.csv，对应 fall 目录。
4. [策略复核](policy/README.md)的六个程序在 P07-policy-cpu-1215 内按其说明运行。短停复算用 [brake_run.py](../../../../scripts/p07cause/brake_run.py) 通过 SSH 做只读原件提取和派生表计算。两类中间结果准备好后，在独立目录执行 [brake_balance.py](../../../../scripts/p07cause/brake_balance.py)、[instant.py](../../../../scripts/p07cause/instant.py)，分别输出 brake-balance.csv、instant.csv，发布时前者名为 brake/balance.csv。额外消融由 [factor.py](../../../../scripts/p07cause/factor.py) 基于正式计分档案计算。
5. 所有角度和速度只取首次终止之前及当拍的原始状态。500 Hz 的接触力和电机力矩记录相对保存的运动状态早 0.2 ms。回放对照使用[原五对已核视频](../review/video/README.md)，本轮没有额外合成新轨迹或改变画面。

## 单位与限制

PPO 归一动作没有单位。部署目标角和关节状态用 rad，机身姿态用度，力、力矩和冲量依次用 N、N·m 和 N·s。时间窗口中的力矩看清有符号均值和平均绝对值。前脚的关节目标经正运动学投影，不能直接当作下发的笛卡尔落足点。全机质心基于质量 15.206408 kg 的 XML；额外向下力对躯干施加，不增加机体惯量。复合组的前向力臂按机身实际航向，短停横向分析按停令时指令航向。

原始记录没有逐脚完整三维地面反力。通过质心速度差分可以计算整机净冲量，不能唯一分配到单脚。几何分解与虚拟输入响应都无法直接证明继续使用替代策略是否会通过。禁止用这些模型诊断替换物理实验结论。
