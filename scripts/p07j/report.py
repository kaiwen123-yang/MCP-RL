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
    lines = [f"# P07J 原生停走交接实验 · {z['at'][:10]}",'',
             f"上海时间 {z['at'][11:19]} 的仿真快照。共 24 个新父、176 个科学位置，另有 4 个同动作复本。"
             "不同分支共享父状态，统计以父为单位。只有同父、同停长的完整对照可以比较。",'',
             "[全部登记位置](positions.csv) · [同父差值](effects.csv) · [现场快照](snapshot.json) · [独立复算](readback.json)",'',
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
    lines.extend(['',f"评分异常 {len(score)} 个父，独立复算异常 {len(errs)} 个父。"
                  f"原 p04-delivery 单例按父结案发布，已从 GitHub 逐件核对 {z['delivery']['verified_assets']} 件。"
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
                    f"首次地面反力差距选解 {val(change.get('response_delay_ms'),1)} ms。")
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
    save(DEST/'README.md','\n'.join(lines)+'\n')
    print(counts,'complete effects',sum(r['valid'] for r in effects))


if __name__=='__main__':
    main()
