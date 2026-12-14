"""Build the Chinese interim research ledger from compact verified receipts."""
from collections import Counter
from pathlib import Path
import json
from snapshot import DEST, rows, export, save

CARDS = dict(short_brake='短制动',hidden_hold='长停')
NAMES = dict(base='提前固定',masked='首摆筛选',late='第五摆全区',both='第五摆筛选',
             twin='同动作复本',one='单向',two='双向')
METRICS = dict(worst_first10_Ns='前十次交接最坏 4 ms 冲量（N·s）',
               worst_first4_Ns='前四次交接最坏 4 ms 冲量（N·s）',
               post_single_N='放行后单足峰（N）', post_total_N='放行后四足合力峰（N）',
               post_4ms_Ns='全窗单足最大 4 ms 冲量（N·s）',post_20ms_Ns='全窗单足最大 20 ms 冲量（N·s）',
               full_slip_m='全程累计滑移（m）',post_J_m='放行后单位净程绝对机械功（J/m）',
               net_m='有向净程（m）',at_60cm_ms='到达 0.6 m 耗时（ms）',to_60cm_J='到达 0.6 m 绝对机械功（J）')


def val(x,n=4,signed=False):
    return '—' if x is None else format(x,('+' if signed else '')+'.'+str(n)+'f')


def pairs(table,checks):
    groups = {}
    for item in table:
        if item['arm']!='twin':
            groups.setdefault((item['job'],item['card']),{})[item['arm']] = item
    effects = []
    for (k,card),group in groups.items():
        d = group['base']
        if d['line']=='grid':
            formulas = {
                'first_minus_fifth_no_mask':dict(base=1,late=-1),
                'first_minus_fifth_with_mask':dict(masked=1,both=-1),
                'mask_minus_unmasked_first':dict(masked=1,base=-1),
                'mask_minus_unmasked_fifth':dict(both=1,late=-1),
                'interaction':dict(masked=1,base=-1,both=-1,late=1)}
        else:
            formulas = dict(two_minus_one=dict(two=1,one=-1),two_minus_base=dict(two=1,base=-1),
                            one_minus_base=dict(one=1,base=-1))
        for test,terms in formulas.items():
            cases = [group[arm] for arm in terms]
            r = dict(job=k,card=card,comparison=test,observed=sum(bool(a.get('steps')) for a in cases),
                     required=len(cases),passed=sum(bool(a['success']) for a in cases),
                     states='|'.join(arm+'='+group[arm]['state'] for arm in terms))
            aud = checks.get(k,{}).get('branches',{})
            ok = all(a['state']=='pass' and a['hard_verified'] and a['port_verified'] and a['full_readback']
                     and (a['arm']==('base' if d['line']=='grid' else 'one') or a['prefix_ok'] is True)
                     and (card=='short_brake' or a['hold_prefix_ok'] is True)
                     and card+'-'+a['arm'] in aud for a in cases)
            if test=='two_minus_one':
                ok = ok and card+'-two' in checks.get(k,{}).get('pairs',{})
            r.update(valid=ok)
            for metric in METRICS:
                if ok and all(a.get(metric) is not None for a in cases):
                    r[metric] = sum(group[arm][metric]*w for arm,w in terms.items())
                else:
                    r[metric] = None
            r['offline_gap_passed'] = (checks.get(k,{}).get('pairs',{}).get(card+'-two',{})
                                       .get('first_plan_change',{}).get('offline_gap_passed')) if test=='two_minus_one' else None
            effects.append(r)
    return effects


def main():
    z = json.loads((DEST/'snapshot.json').read_bytes())
    reports = json.loads((DEST/'readback.json').read_bytes())['jobs']
    data = rows(z)
    effects = pairs(data,reports)
    export(DEST/'effects.csv',effects)
    counts = Counter(a['state'] for a in data)
    audit = [a for d in reports.values() for a in d['branches'].values()]
    events = [a['confirmation'] for d in reports.values() for label,a in d['branches'].items()
              if 'confirmation' in a and not label.endswith('-twin')]
    total = lambda field:sum(a[field] for a in events)
    twin = [v for d in reports.values() for k,v in d['pairs'].items() if k.endswith('-twin')]
    rejected = [a for a in data if a['state']=='refused']
    errs = {k:d['errors'] for k,d in reports.items() if d.get('errors')}
    score = {k:d['score_errors'] for k,d in z['jobs'].items() if d.get('score_errors')}
    alerts = sum(r['offline_gap_passed'] is False for r in effects)
    closed = [k for k,d in z['jobs'].items() if d.get('state')=='ended' and d.get('exit_code')==0]
    published = sum(bool(z['jobs'][k].get('assets')) for k in closed)
    lines = [f"# P07J 原生停走交接实验 · {z['at'][:10]}",'',
             f"上海时间 {z['at'][11:19]} 的仿真快照。共 24 个新父、176 个科学位置，另有 4 个同动作复本。"
             "不同分支共享父状态，统计以父为单位。只有同父、同停长的完整对照可以比较。",'',
             "[方法与核验步骤](METHOD.md) · [全部登记位置](positions.csv) · [同父差值](effects.csv) · [现场快照](snapshot.json) · [独立复算](readback.json) · [反馈组逐摆表](feedback-events.csv)",'',
             "## 执行与签收",'',
             "| 组别 | 预计 | 原判通过 | 未达标或中断 | 未进场 | 工程异常 | 正在执行 | 其余未执行 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for line in ('grid','feedback'):
        for card,label in CARDS.items():
            sample = [a for a in data if a['card']==card and a['line']==line and a['role']=='science']
            count = Counter(a['state'] for a in sample)
            fail = sum(count[h] for h in ('refused','interrupted','task_unmet'))
            other = sum(count[h] for h in ('unissued','pending','waiting'))
            assert sum(count.values())==count['pass']+fail+count['no_entry']+count['technical']+count['active']+other
            name = '减速四格' if line=='grid' else '计划反馈'
            lines.append(f"| {name} · {label} | {len(sample)} | {count['pass']} | {fail} | {count['no_entry']} | {count['technical']} | {count['active']} | {other} |")
    lines.extend(['',f"原输入限位写入前拒绝 {len(rejected)} 支。同动作复本已对读 {len(twin)}/4，"
             f"其中 {sum(bool(t.get('same_action')) for t in twin)} 支实发命令与所有 5 kHz 足力样本逐点相同。"
             f"独立读回共 {len(audit)} 支，含复本，{sum(a['sent'] for a in audit):,} 条控制和 {sum(a['physics'] for a in audit):,} 个物理子步。"
             f"剔除复本并绑定真实触地事件后，{total('lifts')} 次起摆中 {total('confirmed')} 次确认，{total('missing')} 次未确认或观察不足。"
             f"有减速且已确认的 {total('braked_confirmed')} 次中，{total('peak_in_40ms')} 次旧脚局部峰出现在首次减速后 40 ms 内。",''])
    for line,d in z['queues'].items():
        lines.append(f"- `p07j-{line}` · [部署 {d['source'][:12]}](https://github.com/kaiwen123-yang/MCP-RL/commit/{d['source']}) · "
                     f"{d['lanes']} 路上限，已结案 {d['done']} 个父，待核 {len(d['issues'])} 个父。目录 `{d['root']}`。")
    lines.extend(['',f"评分异常 {len(score)} 个父，独立复算错误 {len(errs)} 个父，另有 {alerts} 对附加数值告警。"
                  f"原 p04-delivery 单例按父发布，{len(closed)} 个已结案父中 {published} 个已收讫。已从 GitHub 逐件核对 {z['delivery']['verified_assets']} 件。"
                  "尚在执行的父可有完整子分支，分支签收与原件上传分开计算。",'',
                  "## 反馈是否改变实际执行",''])
    records = []
    for k,d in reports.items():
        for name,r in d['branches'].items():
            p = r.get('preview')
            if not p or not p['choices']:
                continue
            card,arm = name.split('-',1)
            live = z['jobs'][k]['rows'][name]
            records.append(f"| {k.split('-')[-1]} | {CARDS[card]} | {NAMES[arm]} | {p['choices']} | {p['checked_previews']} | "
                           f"{p['disagreement']} | {p['changed_vs_nominal']} | {p['rejected']} | {live['j7']['fallback']} | "
                           f"{p['extra_p50_ms']:.1f} / {p['extra_p95_ms']:.1f} |")
    if records:
        lines += ['| 父 | 工况 | 臂 | 选解次数 | 可行预解 | 两排序不同 | 计划异于名义 | 拒绝候选 | 回退 | 额外耗时中位 / P95（ms） |',
                  '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']+records+['']
    lines += ['单条轨迹上的两种排序不同，只说明存在改选机会。首次计划变化须从实际分支复核。'
              '耗时为单核仿真墙钟，含候选装配、求解与诊断开销，未模拟等量执行延迟。','']
    n = 0
    for k,d in reports.items():
        for name,p in d['pairs'].items():
            if p['right']!='two':
                continue
            n += 1
            change = p.get('first_plan_change')
            label = CARDS[p['card']]
            lines.append(f"### {k.split('-')[-1]} 号 · {label}")
            lines.append('')
            if change:
                lines.append(f"两臂首次选出不同力计划在放行后 {change['release_ms']} ms，第 {change['lift']} 摆。"
                    f"相同状态和候选集下从候选 {change['one']['candidate']} 改为 {change['two']['candidate']}。"
                    f"首节点最大力差 {change['first_stage_N']:.6f} N，全预测窗最大力差 {change['max_horizon_N']:.6f} N，"
                    f"同拍实发关节命令最大差 {val(change['port_rad'],8)} rad，"
                    f"{val(change.get('response_delay_ms'),1)} ms 后首次观测到地面反力差。"
                    f"此前实发命令及受力前缀逐点一致。两次求解的首个优化状态相差至多 {change['qp_initial_gap']:.3g}，该差值单列。")
                if not change.get('offline_gap_passed',True):
                    lines += ['',f"**离线数值告警。** 不同候选的首个优化状态差超过附加诊断线 1e−6，最大差出现在第 {change['qp_gap_axis']+1} 个分量。"
                              "保留该告警。它比较不同计划的求解输出。同一候选在两臂的解相同，实际物理与控制前缀逐点相等，"
                              "原验收门槛和原求解设置未改。以下是按原验收口径的开发对照。"]
                if 'first_tau_Nm' in change:
                    lines.append('')
                    lines.append(f"下一物理子步的实发力矩最大差 {change['first_tau_Nm']:.5f} N·m、单足垂向力最大差 {change['first_fz_N']:.5f} N。"
                                 f"从该决策起计 40 ms 内，旧脚峰值从 {change['one']['old_peak_40ms_N']:.3f} N 到 {change['two']['old_peak_40ms_N']:.3f} N，"
                                 f"同窗最大 4 ms 冲量从 {change['one']['max_old_4ms_Ns']:.6f} 到 {change['two']['max_old_4ms_Ns']:.6f} N·s。"
                                 "该窗口内仍会滚动重规划，不能把整段变化都归给首条命令。")
            else:
                lines.append('尚未检出两个实际分支的计划差异。')
            lines.append('')
            a,b = [z['jobs'][k]['rows'][p['card']+'-'+arm] for arm in ('one','two')]
            valid = next(e['valid'] for e in effects if e['job']==k and e['card']==p['card'] and e['comparison']=='two_minus_one')
            if valid:
                lines += ['| 指标 | 单向 | 双向 | 双向减单向 |','|---|---:|---:|---:|']
                for field,title in METRICS.items():
                    x,y = a['metrics'].get(field),b['metrics'].get(field)
                    delta = y-x if None not in (x,y) else None
                    lines.append(f'| {title} | {val(x,6)} | {val(y,6)} | {val(delta,6,True)} |')
            else:
                lines.append('该对未同时达到完整验收条件。保留实际失败或截断，不以短观察窗的低代价计作改善。')
            ref = z['jobs'][k]['rows'].get(p['card']+'-base')
            if ref:
                lines += ['','与同父首摆固定减速的比较单独列出。','',
                          '| 臂 | 原判 | 前十次最坏 4 ms 冲量（N·s） | 单足峰（N） | 0.6 m 时间（ms） | 0.6 m 功（J） |',
                          '|---|---|---:|---:|---:|---:|']
                for tag,t in [('base',ref),('one',a),('two',b)]:
                    s = t.get('metrics',{})
                    lines.append(f"| {NAMES[tag]} | {'通过' if t.get('success') else '未通过'} | {val(s.get('worst_first10_Ns'),6)} | "
                                 f"{val(s.get('post_single_N'),3)} | {val(s.get('at_60cm_ms'),0)} | {val(s.get('to_60cm_J'),3)} |")
            if valid and a.get('events') and b.get('events'):
                if k.endswith('-128') and p['card']=='short_brake' and (DEST/'feedback-128.png').is_file():
                    lines += ['','![128 号短制动按摆次比较双向与单向的旧脚冲量和接替时长](feedback-128.png)']
                lines += ['','#### 同序号交接','',
                          '按放行后起摆序号对齐。两臂在第一次改选后已有各自的状态历史。'
                          '时长由起摆计至脚对确认，冲量是该段旧脚单足最大 4 ms 值。末次若窗口不足则保留空位。','',
                          '| 摆次 | 单向时长（ms） | 双向时长（ms） | 单向冲量（N·s） | 双向冲量（N·s） | 双向减单向（N·s） |',
                          '|---:|---:|---:|---:|---:|---:|']
                slots = [{v['order']:v for v in r['events']} for r in (a,b)]
                for i in sorted(set(slots[0])|set(slots[1])):
                    left,right = (slot.get(i,{}) for slot in slots)
                    def duration(u):
                        return None if u.get('confirmed_ms') is None else u['confirmed_ms']-u['lift_ms']
                    p0,p1 = left.get('old_4ms_Ns'),right.get('old_4ms_Ns')
                    gap = None if None in (p0,p1) or left['old']!=right['old'] else p1-p0
                    lines.append(f"| {i} | {val(duration(left),1)} | {val(duration(right),1)} | {val(p0,6)} | "
                                 f"{val(p1,6)} | {val(gap,6,True)} |")
            lines.append('')
    if not n:
        lines += ['暂无完整的单向、双向实发对照。','']
    lines += ['## 停令末 200 ms 的实测速度','',
              '短制动考查恢复，即使通过，其末段也可能没有静止。长停同时检查最后 101 个控制时点，水平速度不超过 0.05 m/s，角速度模不超过 0.35 rad/s。下列为各新父固定方案的最大值。','',
              '| 父 | 方向 | 入场 | 短制动（m/s） | 长停（m/s） | 长停角速度（rad/s） | 长停连续静止 |',
              '|---|---|---|---:|---:|---:|---|']
    for k,j in z['jobs'].items():
        short = j['rows'].get('short_brake-base',{}).get('hold',{})
        long = j['rows'].get('hidden_hold-base',{}).get('hold',{})
        if not (short or long):
            continue
        still = {True:'是',False:'否',None:'—'}[long.get('measured_still')]
        lines.append(f"| {j['parent']} | {('前行' if j['domain']['route']=='forward' else '倒行')} | "
                     f"{('刚地' if j['domain']['medium']=='rigid' else '软区')} | "
                     f"{val(short.get('actual_max_speed_m_s'),5)} | {val(long.get('actual_max_speed_m_s'),5)} | {val(long.get('actual_max_rate_rad_s'),5)} | {still} |")
    lines += ['','## 减速时机与软区筛选','',
              '性能差值仅计算同父、同停长且均通过的分支。先统计处理是否真的改变命令，再解释性能。'
              '首摆与第五摆的差取首摆减第五摆，筛选差取保留筛选减取消筛选。'
              '完整四格才能计算两者的交互项。见 [逐父差值](effects.csv)。','',
              '| 工况 | 干预臂 | 相对首摆全区有实发差异 | 两臂均通过且已核验 |',
              '|---|---|---:|---:|']
    for card,label in CARDS.items():
        for arm in ('masked','late','both'):
            checks = [d['pairs'][card+'-'+arm] for d in reports.values() if card+'-'+arm in d['pairs']]
            items = [r for r in data if r['arm']==arm and r['card']==card]
            valid = [r for r in items if r['prefix_ok'] and r['success'] and
                     z['jobs'][r['job']]['rows'][card+'-base']['success'] and r['full_readback']]
            changed = sum(bool(c.get('ctrl_rad') and c['ctrl_rad']['first_index'] is not None) for c in checks)
            availability = f"{changed}/{len(checks)}" if checks else '—'
            lines.append(f"| {label} | {NAMES[arm]} | {availability} | {len(valid)} |")
    lines += ['','### 实际改动与结果','',
              '首次减速为放行后经过的毫秒数。各项差值均为该行减去同父同停长的首摆全区固定组，'
              '包含命令相同的零差值。冲量取前十次交接内旧脚最坏 4 ms，功和时间取同一 0.6 m。','',
              '| 父 | 工况 | 臂 | 首次减速（ms） | 软区减速次数 | 单足峰差（N） | 冲量差（N·s） | 时间差（ms） | 功差（J） |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in data:
        if r['line']!='grid' or r['arm'] in ('base','twin') or not r.get('steps'):
            continue
        ref = next(h for h in data if h['job']==r['job'] and h['card']==r['card'] and h['arm']=='base')
        ok = all(t['success'] and t['full_readback'] for t in (r,ref)) and r['prefix_ok']
        def delta(key,digits):
            x,y = r.get(key),ref.get(key)
            return val(x-y,digits,True) if ok and None not in (x,y) else '—'
        lines.append(f"| {r['parent']} | {CARDS[r['card']]} | {NAMES[r['arm']]} | {val(r.get('first_brake_after_release_ms'),0)} | "
                     f"{val(r.get('j7_soft_edits'),0)} | {delta('post_single_N',3)} | {delta('worst_first10_Ns',6)} | "
                     f"{delta('at_60cm_ms',0)} | {delta('to_60cm_J',3)} |")
    missing = [r for r in data if r['line']=='grid' and r['role']=='science'
               and r['success'] and r['full_readback'] and r.get('worst_first10_Ns') is None]
    if missing:
        lines += ['','### 通过停走原判但交接不足十次','',
                  '这些分支仍在原判分母中。用缺失值保留前十次交接指标，避免因少走几步获得虚假的低成本。','',
                  '| 父 | 工况 | 臂 | 已确认次数 | 放行后单足峰（N） | 到 0.6 m（ms） |',
                  '|---|---|---|---:|---:|---:|']
        for v in missing:
            lines.append(f"| {v['parent']} | {CARDS[v['card']]} | {NAMES[v['arm']]} | {v['confirmed']} | "
                         f"{val(v.get('post_single_N'),3)} | {val(v.get('at_60cm_ms'),0)} |")
    complete = [v for v in effects if v['valid'] and v['comparison']=='interaction']
    if complete:
        lines += ['', '### 同父四格全部通过时的交互项', '',
                  '筛选效应为保留筛选减取消筛选，交互项为首摆筛选效应减第五摆筛选效应，均用前十次旧脚最坏 4 ms 冲量。'
                  '若两种启动时机都未遇到软区，零交互不能用于认定筛选在其他地形无效。','',
                  '| 父 | 工况 | 首摆筛选效应（N·s） | 第五摆筛选效应（N·s） | 交互项（N·s） |',
                  '|---|---|---:|---:|---:|']
        for row in complete:
            items = {x['comparison']:x['worst_first10_Ns'] for x in effects if x['job']==row['job'] and x['card']==row['card']}
            lines.append(f"| {row['job'].split('-')[-1]} | {CARDS[row['card']]} | "
                         f"{val(items['mask_minus_unmasked_first'],6,True)} | {val(items['mask_minus_unmasked_fifth'],6,True)} | "
                         f"{val(items['interaction'],6,True)} |")
    lines += ['','## 设计与适用范围','',
              '四格组在 112–127 号交叉正反、入场刚软、重力偏载与摩擦。base 和 masked 从首摆开始，late 和 both 从第五摆开始。'
              '只有 masked 与 both 在原生 WBC 减速时筛去软区脚。其他控制通道仍会用仿真接触信息。'
              '短制动 0.5 s 看恢复，长停 1.5 s 另查最后 101 个 500 Hz 时点的连续静止，放行后各 4 s。','',
              '128–135 号的两种控制器共用 PPO 6201、LF65 7661、动作与硬限位。每个有效时刻求四个 14 节点力计划和当拍全身预解，'
              '比较计划接替、延后一或两节点及未接替，情景只延伸到旧脚预计卸载或五个重叠节点。'
              '两臂都排除不可行候选，单向只按解析预测排序，双向另计旧脚受力、跟踪残差与执行余量。'
              '真正执行时按当前接触重算 WBC。固定组沿用首摆全区减速。有限情景和当拍预解没有覆盖未来整段全身可行性。','',
              '交接从已承诺起摆计至新对角脚均已触地且各达到 0.1 倍名义体重、持续 201 个 5 kHz 样本。'
              '旧脚 4 ms 冲量用连续 20 个物理子步积分，前四或前十次少一次确认就留空。'
              '峰值与短窗冲量按放行后统计，滑移为全程，机械功使用各关节绝对功率积分。'
              '开发样本不用于推断总体优势，未进行实机、实时或端到端学习验收。','',
              '在本分支运行 `python -B -X utf8 scripts/p07j/snapshot.py` 和 `python -B -X utf8 scripts/p07j/report.py` 可做一次复核。'
              '前者只读 D57 和 GitHub，后者只读本机小型回执，均不派发物理或训练。']
    # Keep the pilot interpretation attached to just this parent even as new
    # parents finish. Do not turn the initial case into an aggregate claim.
    pilot = {e['card']:e for e in effects if e['job']=='P04-dev-J7-feedback-128'
             and e['comparison']=='two_minus_one' and e['valid']}
    if set(pilot)==set(CARDS):
        s,h = pilot['short_brake'],pilot['hidden_hold']
        lines[4:4] = ['**先导结果。** 128 号在两种停长下都出现同一状态、同一候选集、不同 MPC 计划和实发命令。'
            f"相对单向，双向组前十次交接最坏 4 ms 冲量分别变化 {s['worst_first10_Ns']:+.6f}、{h['worst_first10_Ns']:+.6f} N·s。"
            f"前四次指标却分别变化 {s['worst_first4_Ns']:+.6f}、{h['worst_first4_Ns']:+.6f} N·s，"
            f"长停四足合力峰变化 {h['post_total_N']:+.3f} N。"
            '两种停长来自同一个父。该结果证明反馈进入执行，尚不支持整体性能更优。','']
    save(DEST/'README.md','\n'.join(lines)+'\n')
    print(counts,'complete effects',sum(r['valid'] for r in effects))


if __name__=='__main__':
    main()
