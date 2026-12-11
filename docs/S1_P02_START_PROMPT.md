> 2026-12-11 现场修订。用户要求仅在操作者电脑通过 SSH 远控开发，禁止在 D57 使用 Codex CLI。原文提到的服务器模型调用、登录检查和八个草稿节点全部取消。运行图使用经远程开发和自测后冻结的执行器。下方原方案用于查阅实验设计与验收条件，现场状态见[每日工作日志](S1_DAILY_WORKLOG.md)。

# D57 上的 Codex 启动词

把下面整段交给能够访问 D57 的 Codex。当前任务的授权包括清理项目内可验证无用副本、实施第三版方案、在独立 tmux 启动开发与实验并将结果交到本仓库。没有实机指令或恢复旧 E3/F3 的授权。

```text
在 D57 的 kaiwen123-yang/MCP-RL 开展 P02。先获取 origin/main，验证基线 1acbe857 是祖先，当前版本含 docs/S1_P02_PLAN.md、docs/S1_P02_REVIEW_20261211.md、scripts/p02x 和 experiments/terrain_memory/p02x/development.json。读 AGENTS.md 当前入口、两份文档、docs/research/20261211-p02/ 的 VIDEO、MATERIAL、METHODS、STORAGE，以及旧 scripts/p01/runner.py、delivery.py、journal.py、scripts/w61/lease.py。老的 E3/F3 继续暂停，冻结身份、原分母与历史结果不改。用户已同意介质、任务、并行和回收方向，不要重复问路线。

目标是一次完成 T0–T9，能并行的开发、验证和试验并行推进。现场可靠性优先。无需留在聊天中监工。所有后台进程 deadline=null、wall_deadline_enabled=false、kill_on_conversation_end=false，不写墙钟超时、任务预计结束时间或超时杀进程。保留物理时域、数值失败、统计停止与用户手动停止。禁止用“程序已发”冒充“实验已通过”。

T0。用独立干净工作树，不对运行中仓库 pull、reset 或清理。检查 git worktree list、现有 tmux、W61 租约、cgroup、磁盘、inode、nvidia-smi。确定 D57 的 /root/autodl-tmp/MCP-RL-p01-runtime 和原池归属。若路径或身份不同，核对真实位置，修正适配器并测试，禁止绕过回执。只读盘点全部项目树与大于 100 MB 的文件，不碰其他项目。先按 STORAGE.md 跑 inventory 和 upload，P01 已有 26 份资产无缺不重传。对 W61/W63 及未登记的新结果，先用相应原版交付程序检查闭合、敏感信息和引用，按不可变 ID 及摘要补传缺件到 GitHub，逐个回读大小和 SHA-256，核对卷内成员。核验一致、确认无下游用途、没有租约、lsof 无占用才按逐件清单干跑再删除。保留项目所需的代码、运行环境、父状态、分叉快照、权重、检查点、未闭合任务、material.so、复核索引。查清后在新运行树 work/p02x/consumers.json 写真实消费者，signals 至少含 L3_extraction 和其他所有读取原始块的任务，影片也登记，未知则保护。抽取前不删信号。L8 自动回收限定 P01 已登记白名单。其他历史件另用有证明的清单处理。记录路径、大小、SHA-256、远端地址、实际释放字节和保留原因。GPU 仅处理本项目已经退出父进程、无租约、无活跃作业和复现用途的残留，核对 PID 启动时刻，正常 tmux、孤立但仍运行的正式任务与其他用户任务都保留。不做全卡重置。不要向 H 盘或个人电脑回档，不为已核验原件再打包。

T1。先在隔离开发树读 resident.py、design.py、develop.py、storage.py、test_*.py。检查同一图是否已运行或部分结算。现有首图有 47 节点，8 个是开发草稿。优先补齐单 Git 写者、事件触发的北京时间日报、已闭合新件的远端发布及幂等回收，扩展预注册图和消费者依赖。每批加入新信息任务，资源不足排队，单支异常只挡下游。仅发布允许额外重试五次并递增间隔，提交或上传响应丢失先查远端摘要。物理任务已发无终态严禁盲重发。开发 CODEX_HOOK=1，只在独立工作树调用 codex exec --sandbox workspace-write 和固定提示，草稿与原工作树隔离。不得让模型输出直接作为 shell 命令。需要自动晋级的节点须实现受控单元测试、原版与候选 E30、差异核验、单写者冻结到新 SHA、下一图按哈希接力。未通过不得自行合并。现有版本只出草稿。受阻写 work/p/REVIEW.md 不停别的车道。

T2–T8。执行 S1_P02_PLAN 的条件。L1 做 9 个数值收敛与 12 个边界敏感性，先修空载虚力、载荷覆盖和床深，再放虚拟承压板、环剪和 384 试件。L2 物理先验有出处、足尺度重标、后验留出，不能把负系数截零。L3 从 P01/rv3 读真实足迹，保存 5 kHz 轨迹和逐足证据，过 M2 接 1536。L4 先开刚性和 TM02 逆落足与两次交接，按误差盒验收，再补 TM-P 共 1440。L5 做 0.30 m 窄带、64 次噪声、三时钟事件与失败计分，G1–G3 全过后按每土 8 个配对情境一块自动接到 64，上限 768 回合。L6 并行做 GPU Go2 双向耦合、2 s 回放和完整反馈步吞吐，过 R1 接基线 PPO。L7 原版 B 早预警、镜像 A、三种 E60 分别晋级 E300→E600、分段 MPPI 与 B3。新增执行器在冻结前登记 extensions.json 与 chains.json，前置门返回 ok、passed 实值。现有 design 只是组合枚举。未实现的部分优先现场实现，余项登记成可接续开发任务，不能因一条物理线未过停止其余开发。禁止改旧门槛让不合格回执通过。

T9。部署独立的 /root/autodl-tmp/MCP-RL-p02x-<冻结SHA前12位> 工作树。按 P01 真实启动回执布置 work/envs/d57、work/upstreams、原池等依赖。若缺 warp-lang 1.20.0、scipy、scikit-learn、threadpoolctl，使用新树隔离环境，不改正在运行的旧环境。用清洁环境显式传入 PATH、HOME、TERM、语言环境、必要的 CUDA 和登录环境，不能把凭据写进 Git。检查 codex CLI 能在该账号工作。测试假作业、崩溃恢复、资源不足、回执损坏、缺卷、占用保护、分批推进、自动发布与释放。单卡按实际空闲显存授信。总预算每车道 CPU 2/2/5/5/4/2/2/1，GPU 40/4/0/0/0/40/0/0 GiB，保留至少 8 GiB。先按 W61 当前有效并发宽度派发，不改共享池上限，不重复已核验的物理 ID。

进入干净运行树后按本文件下面的自测和启动命令执行。首个调度器进入 tmux 后立即核对 state.json、W61 运行租约、首个真实子进程命令与 CPU/GPU 采样，不能把 waiting 写成 running。发生启动错误先修复并核原回执，不等待数小时训练。确认独立运行后，写 docs/S1_DAILY_WORKLOG.md 与脱敏启动回执，按快进核对远端 SHA，然后退出 Codex，让常驻队列自行推进。汇报机器、运行树和 SHA、图哈希、tmux、各车道首个实跑或具体受阻、清理前后及下一门。不虚构实验结果，不留人盯屏。
```

## 在已部署的冻结运行树内自测与启动

```bash
source scripts/autodl_d57_env.sh
export PYTHONPATH="$PWD/scripts:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s scripts/p02x -t scripts -p 'test_*.py'
python -B -m p02x.material_fit
python -B -m p02x.resident check
CODEX_HOOK=0 bash scripts/p02x/launch.sh
tmux -L s1-p2 list-sessions
tail -n 30 work/p02x/runner.log
```

检查 `work/p02x/graph.json`、`work/p02x/state.json`、`work/p/REVIEW.md` 和原池 `jobs/p02x-*.json`。重连用 `tmux -L s1-p2 attach -t p02x`，只需断开时按 Ctrl+B 后按 D。已在运行的会话无需重启。`check` 只打印图，不派发物理任务。以上命令须在 D57 具备依赖和登记的工作树内执行，网页会话未代为启动。
