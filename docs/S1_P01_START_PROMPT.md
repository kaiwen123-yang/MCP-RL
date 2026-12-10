# P01 · 直接交给联网 D57 的 Codex

复制下方整段。执行前提为能访问原 D57 及官方 GitHub。无需到个人电脑回档。

```text
在 kaiwen123-yang/MCP-RL 开展 P01。主线是面向自扰动可变形地面的空间材料记忆与模型引导强化学习四足机器人运动控制方法。直接实施、验证并启动后台，不要仅重写计划。用已有 SSH 别名 autodl-d57 或 D57 本机。禁止跨项目改动、停止其他任务、重启旧 W63、解除 E3/F3 hold 和实机下发。

按顺序读 AGENTS.md 顶部 P01、docs/S1_P01_REVIEW_20261210.md、docs/S1_P01_PLAN.md、experiments/terrain_memory/p01/dev.json、scripts/p01/runner.py 与 docs/S1_DAILY_WORKLOG.md 最新段。旧 B1 20 位置和 74 总账永远分列。查 GitHub main、已有 P01 回执、tmux -L s1-p01-d57 ls、W61 池记录及运行中进程。如果同任务在跑，仅核实它及发布状态，严禁建立第二套同号运行。

若为首次部署，在 D57 原仓库 git fetch origin main，核对来源和工作树。在 /root/autodl-tmp/MCP-RL-p01-runtime 建立独立 detached worktree 固定这次含 P01 实现的已推提交。若已有 P01 状态，使用其 source 原提交与原工作树，绝不跟随日志更新切换代码。work、work/w63/jobs、work/p01 必须是该树自己的真实目录。仅读取或按需链接原 D57 已校验的 work/envs/d57、work/upstreams/mujoco_mpc、work/assets 下必要权重、work/w56-r60/columns.so 等冻结依赖。不要把 work 整体链接到旧树，不覆盖原文件，不装改系统或 base。保留 /root/autodl-tmp/MCP-RL-w59、MCP-RL-w63/work/w63/jobs、MCP-RL-w62、MCP-RL-w61-joint/work/w61/pool 的在用原件。如缺源，按机器登记和可信原始分卷恢复到隔离区，核对摘要，禁止用另一个父替代。

执行前确认 CPU 组、可用配额、RAM、GPU、空间、inode、共享租约、其他项目和旧 PID。核对 origin 的 fetch/push 指向官方仓库，gh 和 git 非交互授权、ffprobe、NVENC、EGL 可用，不输出任何凭据。没有凭据时保护待交付文件，不用代理账号绕过，不阻塞可独立做的科研。Python 使用项目环境，保持每个数字库单线程，检查 site 与 paired 的输入路径，勿用 python -O。在隔离树执行
source scripts/autodl_d57_env.sh
export PYTHONPATH="$PWD/scripts:$PYTHONPATH" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export P01_COMMIT="$(git rev-parse HEAD)"
python -B -m unittest p01.test_runner
python -B -m p01.tasks site
bash scripts/p01/launch.sh check --foreground
检查 work/p01/check/runner.log 末行 launcher_exit=0 和 6/6。核对源引用与 site 结果。用小范围修补解决真实的不兼容，修补先测试、登记新摘要并推 GitHub 后再取前缀，不准替换原实验分母或篡改回执。若已经领过物理身份，保持旧号不变，不自动以新提交重发。

部署完成只启动一次
bash scripts/p01/launch.sh d57
使用 tmux -L s1-p01-d57 ls 和 work/p01/d57/{runner.log,state.json,logs} 确认实际已经开始，验证 site、首个共享租约、输入身份和后台进程能独立继续。只在需要诊断时 attach，Codex 退出不 kill、不设置整轮或单任务墙钟截止、不写 timeout 或 kill-after、不要求一直读日志、不因为聊天结束撤租。由调度器每次读到完成回执自行接续下一可执行节点。若未通过现场准入，准确报告失败和可独立推进的结果，不把创建 tmux 当成开训。

四父上限 22 个新开发分支，两个历史按父并行，父间按共享池并发。按计划验证一次引导 70 ms、首次保护、可执行绕行、同输入旧 90 ms 档案对照。完整保留失败与未发，记录步态、全程功、终点、动作、约束、接触证据。保护指令与真实减载分开，未提交、不可执行和未命中分开。另核 GPU 4096 组换标和 CPU 一致性。严禁把 loaded/fresh 隐藏位偷喂策略。不启动未获证据支持的正式 RL 或旧长程。P02 可在独立开发树并行实现同址下一周期的可达性、+11 秒同终点评分、组合 B 首坏矩阵取证和候选时间轴回归。勿热改 P01。

自动上传影片与合规原件，核实 GitHub 上的每卷 SHA-256、大小、来源、片数、PTS，详细追加同一份 docs/S1_DAILY_WORKLOG.md。若仅交付或日志失败，恢复网络/凭据后同一冻结目录重启同一命令；也可以独立执行 python -B -m p01.journal。若出现 issue，先核物理进程和临时文件，恢复已有回执。不得删除锁或 issued 文件强制重算。严禁 Windows H 盘或用户电脑重复归档。清理只针对已证实远端可恢复、不再被引用且不影响训练与复测的本项目无用副本，保留必要依赖、源快照、恢复账本，禁止粗暴清目录或显存。

向我返回运行 SHA、工作树、tmux 会话、实际租约和进程、已完成/正在运行/未发/受阻分母、首条可核实证据、日志路径、GitHub 链接和未解决的问题。后台运行时允许退出 Codex，不要守到实验结束。
```

## 查看和恢复

在同一 D57 运行树中可随时查看进度。原进程还活着时不重复启动。

```bash
tmux -L s1-p01-d57 ls
tail -n 40 work/p01/d57/runner.log
python -m json.tool work/p01/d57/state.json
tail -n 10 work/p01/d57/logs/journal.log
```

退出 tmux 窗口使用 Ctrl-b 再按 d。自然完成后会话消失，检查日志末尾、实际回执和远端结果。程序只保证固定登记的任务接续。机器重启或技术异常后重新执行同一启动命令时，已完成节点先核摘要，已发而缺终态的物理节点留在待核状态。
