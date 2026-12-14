"""Produce the operator's research dashboard from a single, checked snapshot."""
from pathlib import Path
import json,statistics as stat,datetime as dt
s=Path(__file__).resolve().parents[2]/'results/terrain_memory/p07'
v=json.loads((s/'status.json').read_bytes())
t=v['completed_audit_at']
x=v['active_workers']
gpu=v['gpu']
def groups(z,key='states'):
 return '，'.join(str(c)+' '+k for k,c in z[key].items())
def completed(prefix):return [a for a in v['predictors'] if a['task'].startswith('P04-dev-S7-'+prefix) and a['complete']]
def active(k):return v['queues'][k]['states'].get('done',0)
out=[f"""# P07 交接控制实验进度

北京时间 {t} · D57 仿真与离线预测 · 按 W61 身份与真实进度复核

[时间估算](ETA.md) · [执行方案](../../../docs/research/20261214-p07/README.md) · [每日工作日志](../../../docs/S1_DAILY_WORKLOG.md) · [按任务的数据](status.json) · [双向 MPC 与 WBC](https://github.com/kaiwen123-yang/MCP-RL/tree/p07-joint-20261214/results/terrain_memory/p07j) · [分层 PPO](https://github.com/kaiwen123-yang/MCP-RL/tree/p07-ppo-20261214/results/terrain_memory/p07p)

## 三个问题分别检验

高层分层 PPO 在真实控制权限下验证立即提交、等待与新接触信息。力觉 Transformer 在旧轨迹和新增域检验可靠承重时刻、旧足受力和动作差。MPC 与全身控制在同一进场状态验证预解代价反馈能否改变实际命令和交接结果。三组结果分别计量，当前没有把新预测模型赋予整机下发权限。刚地 50 Hz 关节 PPO 作为独立步态诊断。

## 调度与资源

本次核查有 {x.get('GPU',0)} 个 GPU 作业进程、{x.get('CPU',0)} 个 CPU 作业进程。GPU 利用率 {gpu['util_pct']:.0f}%，显存 {gpu['used_mib']:.0f} / {gpu['total_mib']:.0f} MiB。CPU 样本约 {v['cpu']:.1f} / 25 核，数据盘余 {v['free_disk_gib']:.1f} GiB。状态采自一段检查时间，管理器与实际作业的读数可以相差一轮刷新。done 包括有正式回执的科学失败。

| 队列 | 设计分母 | 现场 | 管理器异常数 |
|---|---|---|---:|"""]
for key,den in [('rigid','24 训练和 72 末评'),('final','12 预测器末权重'),('comparison','独立情景、轻量卷积及全层微调各 3 次'),('aged','21 份权重各 7 种观测'),('external','1 数据任务与 21 个外测，依赖原生四格'),('grid','16 父共 128 位置，另有 4 次同动作复核'),('feedback','8 父 48 位置'),('P7','32 训练父，16 外检父，6 次更新或汇总'),('S7-night','至多 6 个整组，96 位置可选'),('P7X-queue','32 核心父和 32 候补父，24 个位置/父')]:
 r=v.get(key,v['queues'].get(key))
 if r is not None:out.append(f"| {key} | {den} | {groups(r)} | {len(r.get('errors',r.get('issues',{})))} |")
out.append("""
## 扩展 GPU 实验

主目标为检验延迟与持包下的泛化，以及同历史候选是否真的能选对。全层训练使用 1,920 窗，峰差分层训练使用 1,152 窗。每份优化 2,048 步，按编码器首层、末层及解码器参数变化验证更新。下表为实测进度。候补待启动的身份均不算成已执行。
""")
for k,q in v.get('increased',{}).items():
 out.append(f"- {k}　{groups(q)}，异常 {len(q.get('issues',{}))}")
out.append("""
| 模型 | 步数 | 批量 | 窗 / 秒 | 峰值实分配 MiB | 保留峰值 MiB | 末端核验 |
|---|---:|---:|---:|---:|---:|---|""")
for r in v.get('highmem',[]):
 out.append(f"| {r['job'][11:]} | {r.get('optimizer_steps',0)} | {r.get('batch','—')} | {r.get('samples_s',0):.0f} | {r.get('allocated',0):.0f} | {r.get('reserved',0):.0f} | {'是' if r['complete'] else '待完成'} |")
out.append("""
## 力觉判断

读取旧 J6 仿真 372 个不同分支的 4,365 个摆次，得到 17,206 个预测时刻，按父分为 10,039 / 3,508 / 3,659 个训练、验证、开发外检窗口。P06 预训练和本轮新划分分别说明。这里的外检只评价本轮保留的 6 个父，窗口、种子和同父动作对并非独立实物试验。对已完成种子等权平均。时间误差只看可确认事件，过界事件是 180 N 开发阈值。足力曲线按 2 ms 分块，峰与短窗冲量的标签来自 5 kHz。

| 配置 | 末端核验 | 承重时间 MAE ms | 旧足峰 MAE N | 4 ms 冲量 MAE N·s | 风险 Brier | 有效动作对中排对数量，按种子 |
|---|---:|---:|---:|---:|---:|---|
""".rstrip())
for label,k in [('基础','plain'),('角色','role'),('动作','action'),('角色和动作','joint'),('独立情景','independent'),('轻量卷积','tiny'),('全层微调','full')]:
 Q=[a['test']for a in completed('') if a['task'].split('-')[-2]==k]
 if not Q:continue
 def avg(name):return stat.mean(c[name]for c in Q)
 order='、'.join(f"{round(c['paired']['same_order']*c['paired']['informative'])}/{c['paired']['informative']}" for c in Q)
 if k in ('plain','role'):order='不读动作，配对持平'
 out.append(f"| {label} | {len(Q)}/3 | {avg('time_mae_ms'):.2f} | {avg('peak_mae_N'):.2f} | {avg('impulse_mae_Ns'):.4f} | {avg('risk_brier'):.5f} | {order} |")
out.append("""
同种子的主四臂初始权重一致与相同采样序列，改动为是否提供足间角色和预先声明的动作方案。动作差至少 1 N 的 78 对仅占 2,316 个匹配组合的一小部分。基础和角色模型看不到候选差，持平不能当作排序正确。实际控制增益需要同权限原生比较。轻量卷积骨干从头训练，预训练差异也会影响表现。

## 刚地训练诊断

| 种子 | 配置 | 已完成 / 512 | 优化器更新 | 末层权重变化范数 | 最近 20 轮中位秒 |
|---:|---|---:|---:|---:|---:|""")
for a in sorted(v['gait'],key=lambda z:(z['seed'],z['arm'])):
 out.append(f"| {a['seed']} | {a['arm']} | {a['update']} | {a['steps']} | {a['actor_delta']:.5f} | {a['last20_s']:.1f} |")
out.append("""
训练期交换计数和停止奖励均为代理信号，最终用包含停稳、有向进度和有序换支的 E12 计分。上轮与本轮新的六个训练种子按组报告，不择优挑选。

## 原生试验

| 组别 | 已完成父 / 读取到的父 | 已有分支记录 | 已过原判 | 失败保留 |
|---|---:|---:|---:|---:|""")
for label,kind in [('原生四格','J7-grid'),('双向反馈','J7-feedback'),('分层决策','P7-h'),('分层外检','P7X-x')]:
 group=[r for r in v['native'] if '-'+kind+'-' in r['task']]
 cases=[k for r in group for k in r['cases']if not k['name'].endswith('-twin')]
 passed=sum(bool(k['success'])for k in cases)
 out.append(f"| {label} | {sum(int(z['complete'])for z in group)} / {len(group)} | {len(cases)} | {passed} | {len(cases)-passed} |")
out.append("""
原生表只含已可读的物理分支文件，排除同动作复本。未进场、未签发和复用要回到对应支的登记表查看。0.5 秒短卡按制动恢复要求，1.5 秒长卡要求末段停稳。两者的同源记录不能相加视为独立试验。

| 实际先导 | 净进度 m | 绝对功 J | 滑移 mm | 全段单脚峰 N | 第四次确认 ms |
|---|---:|---:|---:|---:|---:|""")
for g in v['native']:
 if g['task'].endswith(('feedback-128','h-000')):
  for r in g['cases']:
   if all(r[k] is not None for k in ('progress','work','slip','peak','fourth')):
    out.append(f"| {g['task'][-3:]} {r['name']} | {r['progress']:.4f} | {r['work']:.3f} | {1000*r['slip']:.3f} | {r['peak']:.2f} | {r['fourth']:.1f} |")
out.append("""
128 短卡双向相对单向，整段峰值降低约 4.47 N、进度少约 4.1 mm。在共同 0.6 m 上单向 3,198 ms、54.610 J，双向 3,210 ms、55.074 J。因此没有全指标优势。113 长停 base 已走满 27,500 个物理子步却未满足静止窗口。应对照完整父集，不能只报成功样例。
""")
for x in v.get('gates',[]):
 out.append(f"- 分层批 {x['batch']}，状态 {x['status']}，可评分父 {x['n']}，接受更新 {x['accepted_steps']}。")
out.append("""
## 异常和交付

- 原四张 force-7661 梯度作业缺少 AdamW 参数更新，已定向中止，留档且排除。见 [错误记录](invalid-gradient-only.json)。
- 原 forecast-7661 实际完成 2,048 步，预测时间与观察时间在导出时重名，四份权重已由 final 单独重新验收，训练没有重复。两个旧 stress 入口因加载器不匹配被拒，改用 aged 重新校验。原始失败永久保留。
- 训练身份与上传独立计数。S7 研究资料在本分支，原件由 D57 交付单例直接上 GitHub。仅移除[十三个临时源码传输包](transfer-cleanup.json)，没有移除训练、测试或恢复依赖。""")
proof=v.get('online_check')
if proof:out.append(f"- 线上复查 {proof['p07']} 份本轮资产，另核 {proof['older']} 份 S6。比较标签、ID、名称、状态、大小、链接和 SHA-256，合计 {proof['bytes']:,} 字节。没有重新下载大件。")
out.append("""
## 自动接续

北京时间 12 月 15 日 16 点是候补工作量目标。已发作业按轮次或物理场景自然结束，不设整轮强停。P07-throughput 另查高显存训练和候选方案评测。P07-run 监督八条主线，P07-overnight 每 90 秒检查主管理器、刚地候补、P7X、交付队列并按小时留记录。仅在身份、锁和暂停状态符合条件时恢复管理器。电脑关机不影响运行中的服务器 tmux。实际服务器重启、停机或欠费将中断 tmux。

[单次复核脚本](../../../scripts/p07/read_pc.py)在 PC 通过既有 SSH 读取。未完成的明细与预计时间会随运行更新。""")
(s/'README.md').write_text('\n'.join(out).rstrip()+'\n',encoding='utf8',newline='\n')
