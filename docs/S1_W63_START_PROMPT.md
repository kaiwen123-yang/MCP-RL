# W63 运行中纠偏启动提示词（2026-12-03）

**现场续接（12 月 3 日）**　科学调度器 PID 333309 已合并 hold，完整保护名单、首笔 superseded 和缓存尾部见[现场回执](../results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/reorientation/hold-effective.json)。新开发源码在 D57 的 `/root/autodl-tmp/MCP-RL-w63-reorient` 正常整合，科学工作树 `/root/autodl-tmp/MCP-RL-w63` 使用原调度器按登记的提交执行。后续接手先查[运行索引](../results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/index.json)、`rv3-value-*` 同父物理回执、`rv3-ports-*` 匹配观测和 `rv3-paired-physical-endpoint-v1` 配对端点。下文保留首次应用时的操作说明。

以下可直接交给能访问 D57 的 Codex。用户已经授权停止新的 E3/F3 派发、保留正在执行任务、继续 D/P2，以及正常非强推 GitHub；不要再次请求同一授权。尚未执行的原 E/F 大预算不自动放行。本提示覆盖此前的六线正式扩展启动安排，历史合同仍约束各自已发身份。

## 可直接复制

继续 MPC+RL 的 W63。先读 AGENTS.md 顶部、docs/S1_W63_REORIENTATION_20261203.md、experiments/terrain_memory/w63/operations/reorientation-20261203.json、唯一 docs/S1_DAILY_WORKLOG.md，以及最新 w63/index.json。不要从旧“六线计划已发布”段落重新启动整轮。

**第一件事是现场停止新 E3/F3 派发并核回执。** 前次审查只能访问 GitHub，本会话环境 SSH 因系统配置权限错误未连上 D57，所以仓库里的 hold 文件只是待应用合并请求，不能当成现场已经暂停。你能连接后，先核 /root/autodl-tmp/MCP-RL-w63 的真实工作树、w63-science PID/tmux、manifest、state、共享租约、物理时钟和已有修改；保留所有有效作业，不另启调度器、不 kill/restart 科学会话。

将 experiments/terrain_memory/w63/operations/hold-e3-f3-20261203.json 的 held 两条规则原子合并到**运行科学根树** work/w63/held-sources.json，保留原有规则及其他字段。前缀必须是 E3-、F3-，source="" 有意匹配其所有源码版本；不加 w63-，不扩为全部 E/F，不将整个请求文件覆盖运行文件。下一节给出仅写这一个文件的示例。若现场位置或已有规则改变，以进程证据核对再做，不覆盖并发修改。

现有调度器会把命中的尚无 state 票据记成 unrun_predecessor / superseded_before_dispatch，原票不复活。已经 submitted 的包括资源等待者全部保留；已缓存的 waiting 批次可能在下一次读 hold 前继续派发。记录请求时间、文件摘要、首次 superseded 时间和这段尾部新增 submitted 的完整名单，保护它们自然结束。确认下一完整调度循环不再新发匹配票据，D/P2与已有任务时钟继续增长，才写“现场生效”。不得把 GitHub 提交或静态索引写成实时确认。

之后按证据依赖推进三条工作流：

1. **科学信号与任务**：复用本次已经完成的12材料原件重算和36条50/100/150N力控柱诊断，别重跑同一材料计算凑工作量。先核实际动作权限；在预登记A起点上做同动作 fresh/loaded 干预、四候选受限先知与最佳无跨足历史/age-only对照。已有独立起点少于16就报告实际数，不补抽成功案例，不窥未来噪声。四动作最好值不是全局天花板，5%必须是物理端点的配对区间。若不可达、路线完不成或动作被投影成同一行为，先修该具体问题，不把它算材料阴性。
2. **D**：现有有效delay/bias/combined与原资格继续，按原自然终止和同身份前序；旧失败源码的hold保留，不把D2误停。检查实际队列预测、硬不可行与数值失败分别记账。不要放软真实执行器/力矩/连续关节/材料硬界。
3. **性能**：用一条代表性冻结E30做端到端逐周期剖析。先复用同tick已有SVD/曲率，再做固定CSC结构的常驻OSQP、更新全部变化数值/热启动；接触模式相同不足以缓存数值零空间。处理pickle和os.fork对native句柄/异步线程的限制。只按匹配负载测3–5倍目标，不承诺已达到，不为96GB显存占满造任务。

新实现只用新身份：C补当前有向路线/回家代价；B先复算世界足印与RR可达域，不先断言yaw是唯一根因；E接因果材料估计/置信，做shared/private/reset/age-only同信息对照；F先用固定规划器或2–4个物理参数，不急着恢复38维联合优化。成败与连续物理代价分开，失败仍计原分母和安全/完成率。按“可利用的物理信号→可靠事件与可完成任务→简单记忆策略→效应量/功效→约10例预登记完整视频与原生记录检查→正式学习→联合训练”推进。没有前置证据不注册数千个未来票据。

允许必要的、基于真实5kHz轨迹和人工视频定位的事件回归；不把旧AGENTS关于全仓mock/hash/import/smoke的限制解释成禁止这项验证。不重写旧事件评分为新成功。训练记录精简只在新身份执行；保存关键事件/失败高频窗口、完整资格评价、必要观测/动作/奖励/RNG与原件，不能为提速失去结算依据。

若当前材料/动作族实用历史价值不足，保留TM02快恢复对照，按未来实物试件测量规划泡棉/凝胶/土的新物理范围。参数先由实测和独立验证确定，不看控制结果调软、不直接放宽2%域、不把旧E600借给新物理。没有实测数据就如实列为待取得，不能伪造标定完成。

日志继续只用 docs/S1_DAILY_WORKLOG.md：当前journal.py已有按上海日期一个自动区块的最小修订，先核代码与进程身份；只在发布事务自然边界切换**独立journal**，不能热换科学worker或重启科学调度器。新格式保留所有旧事件/人工段，此后当天更新同一摘要。日记详细写新增/累计、解决/未解、负结果、变更身份、视频PTS、资源和GitHub回执，不再每批追加同一段。

所有后台 deadline=null、wall_deadline_enabled=false、kill_on_conversation_end=false；不设置整轮墙钟完成时刻。共享25核/96GB按现有租约及真实CPU/RAM/IO/VRAM余量使用，配对原子申请，不能在近满CPU池再叠满载。GitHub正常非强推；必要原件D57直传、核size/digest后无用户电脑二次归档。既有独立H任务按原授权，不新增归档/发布框架、不擅删被引用原件。

最终分别报告：现场hold已生效或仍未证实、保护的submitted/尾部名单、D/P2真实进展、材料与动作信息价值、修改及有限验证、速度实测、实际新增训练/物理、未运行与阻塞、GitHub提交和精确续接点。不要把计划或代码发布写成实验结论。

## 现场合并 hold 的最小示例

先完成上面的 PID/路径核对，在真实科学根树普通 `git fetch origin main` 取得修订对象，**不 checkout/reset 正在运行的树**。下例从明确的远端提交读取请求，科学工作树不必先覆盖。该命令只改本地运行控制文件，不发新实验、不 kill 进程；GitHub发布端不得代执行后声称已应用。已有完全相同规则时不重复增加。

```bash
cd /root/autodl-tmp/MCP-RL-w63
python - <<'PY'
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib, json, os, subprocess

root = Path.cwd()
assert root.resolve() == Path('/root/autodl-tmp/MCP-RL-w63').resolve()
work = root / 'work/w63'
assert (work / 'manifests').is_dir() and (work / 'state').is_dir()
policy = 'experiments/terrain_memory/w63/operations/hold-e3-f3-20261203.json'
revision = subprocess.check_output(['git', 'rev-parse', 'origin/main'], text=True).strip()
request = json.loads(subprocess.check_output(['git', 'show', revision + ':' + policy]))
rules = request['held']
assert {(r['prefix'], r['source']) for r in rules} == {('E3-', ''), ('F3-', '')}
target = work / 'held-sources.json'
before = target.read_bytes() if target.exists() else None
data = json.loads(before) if before is not None else {}
existing = data.setdefault('held', [])
assert isinstance(existing, list)
protected = []
for path in sorted((work / 'state').glob('*.json')):
    state = json.loads(path.read_text())
    if state.get('state') == 'submitted' and path.stem.startswith(('E3-', 'F3-')):
        protected.append({'id': path.stem, 'source_commit': state['source_commit'],
                          'owner_pid': state.get('owner_pid')})
for rule in rules:
    if not any((r['prefix'], r['source']) == (rule['prefix'], rule['source']) for r in existing):
        existing.append(rule)
raw = (json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode()
temporary = target.with_name(target.name + '.request.' + str(os.getpid()))
with temporary.open('xb') as stream:
    stream.write(raw)
    stream.flush()
    os.fsync(stream.fileno())
if (target.read_bytes() if target.exists() else None) != before:
    temporary.unlink()
    raise RuntimeError('Concurrent held-sources edit: re-read and merge; do not overwrite')
os.replace(temporary, target)
print(json.dumps({'requested_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  'policy_commit': revision,
                  'file': str(target), 'sha256': hashlib.sha256(raw).hexdigest(),
                  'protected_submitted_snapshot': protected,
                  'effectiveness': 'pending scheduler receipt; not yet proven'}, ensure_ascii=False, indent=2))
PY
```

文件替换前的检查只减少误覆盖风险，不与其他写者建立共享事务锁；现场应用时先确认没有其他 hold 写者。调度器的已缓存批次竞态仍存在，必须按前述步骤核回执。不要拿它的全生命周期 scheduler.lock 做写者锁而无限等待。
