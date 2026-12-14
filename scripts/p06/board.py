"""Build the source-linked one-shot P06 summary after snapshot.py. No new physics or remote writes."""
import json,csv,collections,statistics as stats
from pathlib import Path
D=Path(__file__).resolve().parents[2]/'results/terrain_memory/p06'
def read(f):return json.loads((D/f).read_bytes())
def save(name,rows):
    if not rows:return
    with (D/name).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
d=read('snapshot.json');jobs=d['jobs'];z=read('delivery.json')
reg={'finish':'原未发步态测试','rescore':'既有轨迹离线补分','gait':'步态 PPO 及辅助学习','panel':'原步态评测（旧队列，勿加总）','fusion':'包龄与解析融合微调','readout':'融合模型离线评测','ground':'材料记忆原生闭环','visits':'GPU 连续回访学习','j6-panel':'原联合队列（已接续，勿加总）','j6-rest':'联合后续分支','night':'夜间已承诺任务'}
doc=['# P06　在何时换支，怎样利用足力和上次踩踏信息','',
    '更新于 '+d['at']+'，北京时间。仅 D57 仿真。[试验设计](../../../docs/research/20261213-p06/README.md) · [每日记录](../../../docs/S1_DAILY_WORKLOG.md) · [原生控制专支](https://github.com/kaiwen123-yang/MCP-RL/tree/p06-joint-20261213/results/terrain_memory/p06j) · [逐项状态](snapshot.json) · [落脚减速独立复核，峰值、冲量、滑移与功](landing/README.md)','',
    '[12 月 14 日五项复核与回放](night/README.md) · 旧评测中的 37 个源目录写入错误由离线补分接续，另 35 个位置由未发测试接续。原队列保留原判。','', '## 执行情况','',
    'GPU 本次瞬时测量为 '+d['gpu']+'，依次是已用显存、总显存、利用率和功耗。分支与作业分开计数，同一训练的三个测试面板不算三种独立权重。','',
    '| 问题 | 任务数 | 已结算 | 运行或已发 | 排队及等待依赖 | 需查 |',
    '|---|---:|---:|---:|---:|---:|']
for k,v in d['queues'].items():
    name=k.split('/')[-1].removeprefix('S6-')
    count=collections.Counter(v['states']);n=sum(count.values())
    if name=='night':n-=count['standby']+count['not_needed']
    if name in ('j6-panel','panel'):n-=count['pending'];count['pending']=0
    status=sum(count[u]for u in ('issued','submitted','running'))
    doc.append(f"| {reg.get(name,name)} | {n} | {count['done']} | {status} | {count['pending']+count['waiting']} | {len(v['issues'])} |")
if 'night'in d:
    v=d['night']
    doc+=['',f"补分与补测均对应旧面板，按原登记去重。24 份步态权重 × 3 套面板，取得正式成绩 {sum(bool(v.get('receipt')) for k,v in jobs.items() if k.startswith(('S6-rescore-','S6-finish-')))}/72。旧面板移交的 35 个未发位置在补测队列统计。",'','### 夜间接力','',
        '北京时间 2026-12-14 15:00 仅作为候补任务启用的参照。服务器将原实验扩展到五个配对随机种子，候补另外启用了 7816，新增 8 项训练、24 项评测和 15 项延迟扫描。未开启的候补不计已承诺工作量。',
        f"本次读取时未启用 {v['unopened']} 项，已经判断无需运行 {v['not_needed']} 项。候补按成组预算决定是否接续，不要求精确收尾时间。已开始的作业不会到点中断。",
        'D57 的 p06-watch 每两分钟检查夜间原队列的运行锁、任务、磁盘与发布服务。白天补分和补测有各自的 tmux，不在该自动恢复清单。仅当原管理进程意外消失且通过安全检查时，尝试按冻结版本恢复管理进程。[服务器快照，见 supervisor 字段](snapshot.json)。不依赖 PC。','',
        '49 号先前的端口超限保留为失败。后续只接未发项目。原队列里已转交的待发位置不重复计数。05 号若已有进程则由原进程完成。']
doc+=['','### 参数更新记录','',
      '| 任务 | 更新 / 预算 | 最近一次记录 |','|---|---:|---|']
for k,v in jobs.items():
    if v['state']!='running' or not k.startswith(('S6-gait-','S6-fusion-','S6-visits-')):continue
    limit=512 if 'gait' in k else 2048 if 'fusion' in k else 256
    live=v.get('live',{})
    doc.append(f"| {k} | {live.get('step',live.get('update','准备'))} / {limit} | {live.get('at',v.get('started'))} |")
if doc[-1].startswith('|---'):doc.append('| 参数训练已完成 | — | — |')
doc+=['','步态组每轮 16,384 个策略决策。力觉微调每步 2,048 个重叠窗口。从第 512 步起按间隔保存中间文件。连续回访每批四次决策与更新。未完成的作业保留已有记录，不能用中间损失判断最终控制效果。原始观测、包龄、门控和二者联合在同种子使用相同的初值和抽样。','',
    '## 机器人仿真中的信号路径','',
    '新起点 72 首次对照使用冻结的大型模型 both-7661。首次控制命令差异发生在 112 ms，足力在 112.2 ms、反馈在 114 ms、MPC 计划力在 118 ms 出现差异。两组均通过短制动恢复。大模型比解析组净推进多 7.22 mm，机械功多 1.20 J，滑移多 0.129 mm，峰值力高 3.34 N。该次 2,250 拍的单线程模型前向耗时中位 85.52 ms，尚不能按 2 ms 实时控制。此证据只说明冻结大模型影响了闭环。新 P06 权重需另行核验。','',
    '原生联合组 160 个计划位置，其中 8 个沿用原始配对记录。最早两张 J6 票各保留启动失败或局部失败，live-72 只补未执行的模型分支，未重复启动已完成解析分支。以下是结果文件中已记录的分支，不按进程退出码冒充通过。','']
physical=[]
for name,job in jobs.items():
    p=job.get('physical',{})
    for k,r in p.get('rows',{}).items():
        if not r.get('steps'):continue
        row=dict(id=name,branch=k,job_state=job['state'],**{x:y for x,y in r.items()if x!='memory'})
        row.update(r.get('memory') or {});physical.append(row)
save('physical.csv',physical)
doc+=['[已记录的分支](physical.csv) · [同一进场来源的干预复算](field-audit.json) · [控制器代码](../../../scripts/p06/ground.py)','',
    '材料记忆单独安排 12 个软地区域初态，每个初态比较关闭记忆、分段历史、载荷统计与当前形变。所有组共享原控制器。记录来自仿真足力和足位，形变由简化压实模型估计。首次进行修正不代表已经回访过该位置。只有离开后同格重新受载且实际变更才计入重访变化。','',
    '| 配对分支 | 非零修正次数 | 重访修正 | 命令首次变化 ms | 足力首次变化 ms | 净推进差 mm | 滑移差 mm | 功差 J |',
    '|---|---:|---:|---:|---:|---:|---:|---:|']
def num(x,scale=1):return '—'if x is None else f'{x*scale:.2f}'
for k,r in read('field-audit.json').items():
    x=r.get('delta',{})
    doc.append(f"| {k} | {r['nonzero']} | {r['revisit_changes']} | {num(r['applied_ctrl_ms'])} | {num(r['raw_fz_ms'])} | {num(x.get('directed_progress_m'),1000)} | {num(x.get('slip_m'),1000)} | {num(x.get('work_J'))} |")
doc+=['','差值取对应模型减去关闭记忆。只有两条分支都走满才计算位移、滑移和功的差值。部分数据超过训练分布，归一化截断计数已原样保留。','',
     '## GPU 合成材料回访','',
     '每个种子使用相同的初始样本，在两块地面按 A、B、A、B 顺序执行。动作改变后续材料轨迹。以下按第四次选择列极端组合，接近最优要求实际可行且跟踪误差不比最佳可行动作高 1 N 以上。该设置没有完整四足动力学。','',
     '| 配置与种子 | 样本 | 接近最优 | 实际超出 110 N | 误拒 |','|---|---:|---:|---:|---:|']
tables={k:[]for k in ('visits','panel','force','delay')}
for name,j in jobs.items():
    if not j.get('receipt'):continue
    r=read('receipts/'+name+'.json')
    if name.startswith('S6-visits-'):
        for part,block in r['stats'].items():
            for x in block:tables['visits'].append(dict(id=name,split=part,**x))
        v=r['stats']['extreme'][-1]
        doc.append(f"| {name} | {v['n']} | {v['near_1N']} | {v['above_limit']} | {v['unneeded_refusal']} |")
    elif name.startswith(('S6-panel-','S6-rescore-','S6-finish-')):
        c=r['stops'];tables['panel'].append(dict(id=name,seed=r['seed'],arm=r['arm'],panel=r['panel'],original=r.get('original'),new_physics_steps=r['physics_steps'],**{k:c[k] for k in ('n','full','fall','before','dense_settled','speed','progress','post_switch','directed_dense_joint','exchange_joint')}))
    elif name.startswith('S6-delay-'):
        tables['delay'] += [dict(id=name,**x) for x in r['results']]
    elif name.startswith(('S6-cross-','S6-sense-')):
        tables['force'] += [dict(id=name,**x) for x in r['results']]
doc+=['','按种子查看配对结果。配方比较时要同时列出超限、拒绝、误拒和实际可行率。']
for k,rows in tables.items():
    save(k+'.csv',rows)
    if rows:doc.append(f'\n[{k} 逐项读数]({k}.csv)')
doc+=['','## 核验与接续','',
     f"本次共用服务中 P06 的已发布资产有 {len(z['assets'])} 件。[文件和摘要](delivery.json) · [独立 GitHub 核验批次](release-audit.json)。发布服务使用原有的 P04 标签前缀，按提交区分版本。","",
     f"37 个旧评分异常中，{len(z['recovered'])} 个已有完整发布证明，{len(z['offline_scored_awaiting_upload'])} 个已补分待发布。包含新增评测和延迟任务在内，已结束待发布的有 {len(z['awaiting_upload'])} 个。原始异常一直保留在旧清单。",'',
     'PC 端在本分支根目录依次运行 scripts/p06 下的 snapshot.py、field_audit.py、audit_release.py、board.py。前两项从 D57 只读核对，第三项读取 GitHub API，最后一项写此表。更新声称的时间以每个文件内的独立时间为准。','',
     '物理分支结果与计算失败分别保留。S6 的运行由冻结 tmux 队列推进，旧执行端只读核验，本次补分和补测由 S6 独立核实。训练和大件发布不依赖本机持续连接，不设到点终止。']
(D/'README.md').write_bytes(('\n'.join(doc).rstrip()+'\n').encode())
print(len(physical),'physical rows',[(k,len(v))for k,v in tables.items()])
