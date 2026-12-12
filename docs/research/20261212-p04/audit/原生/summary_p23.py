"""Summarize current P2/P4 and P3 compact readouts. No remote access."""
from pathlib import Path
import json
base=Path(__file__).resolve().parent
lines=[]
def add(txt=''):lines.append(txt)
def fmt(x):
    if x is None:return '—'
    if type(x)==bool:return str(int(x))
    if type(x)==float:return f'{x:.5g}'
    return str(x)
def table(head,data):
    def one(row):
        assert len(head)==len(row)
        add('| '+' | '.join(map(fmt,row))+' |')
    if not data:
        add('本次未见可计分的对应回执。')
    else:
        one(head);one(['---']*len(head))
        for row in data:one(row)
    add()
def get(t):
    q=json.loads((base/(t+'_checked.json')).read_bytes())
    parents=[(int(p['path'][-2:]),p) for p in q['parents']]
    rows=[(i,r) for i,p in parents for r in p.get('rows',{}).values()]
    unread=sum(len(p.get('issues',[])) for i,p in parents)
    remaining=sum(p['planned']-len(p.get('rows',{})) for i,p in parents if p.get('state') in ('reconcile','no_source','no_decision','permission_mismatch','commitment_mismatch','hard_row_failure','causal_prefix_mismatch'))
    add(f"从 `{q['root']}` 读取的截面为 {q['captured']}。已有 {len(rows)} 条已结子分支可读，{unread} 条核验异常。因已知父状态阻断仍未得到子结果的有 {remaining} 个位置。没有回执的父单列，不能判为失败。")
    add()
    if unread:
        for i,p in parents:
            for x in p.get('issues',[]):add(f"- {i:02d} {x.get('branch','')} {x['error'].splitlines()[-1]}")
        add()
    return parents,rows
add('# P2、P4 与 P3 的原生回执')
add()
add('本表根据实际已落盘的子结果生成。各方法按父内固定次序执行，中途停止可能导致后续方法缺席。共同样本尚未形成时不排名。空值表示不存在该事件或没有完整观察。')
add()
add('## P2、P4 未知禁步时长与预告')
add()
p,rows=get('P2')
out=[];pairs=[]
for i,g in p:
    if not g.get('entry'):continue
    e=g['entry'];s=g['spec']
    out.append([f'{i:02d}',g['state'],s['route'],e['medium'],e['kind'],e['live_commit'],e['age_ms'],e['directed_mean_mps'],e['directed_min_mps'],e['moving_200ms'],e['mask_ok'],len(g['rows'])])
    for v in g['comparisons']:
        if v['same_arm'] or v.get('notice_vs_edge'):
            pairs.append([i,v['left'],v['right'],v['first_external_ms'],v['prefix_pass']])
table(['父','状态','方向','指定脚下','实际相位','承诺 ID','上一次起摆距今 ms','前均速','前最低速','逐拍资格','掩码匹配','已读'],out)
bad=[i for i,g in p if g.get('entry',{}).get('moving_200ms') is False]
if bad:
    add('**入停资格和原始成败必须分开。** 父 '+', '.join(str(i).zfill(2) for i in bad)+' 的入停前 100 拍至少一拍沿指定方向速度低于 0.05 m/s。进场按均速门允许分叉，放行后的最终原判却要求逐拍达标。所以无论控制表现如何，这些父的实际放行卡都无法通过原判。“除入停外”是保留其余原条件的事后诊断，不覆盖原结果。')
    add()
add('### 逐臂结果')
add()
out=[]
for i,r in rows:
    c=r['chain'];v=r['coupled'];post=r.get('post',{})
    out.append([f'{i:02d}',v['group'],r['card'],r['arm'],r['completed'],r['registered'],r.get('without_entry_gate'),r.get('hold_success'),
      v['inherited_preserved'],c['no_new_actions'],len(c['unbound']),r.get('first_lift_ms'),c['load2_ms'],r.get('recovery_after_load_10_ms'),
      r.get('signed_progress_last_sample_m'),post.get('mask_match_fraction'),v.get('actual_impulse_Ns'),r['stop']])
table(['父','组','卡','方法','走满','原过','除入停外','永不放行持停','已承诺履约','无新增违规','默认步','首摆 ms','二次承重 ms','承重后恢复 ms','有向净程 m','复步材质匹配率','扰动 N·s','中止'],out)
add('受力按 5 kHz 原始信号确认。承重后恢复要求两只脚各有至少 4 ms 低于 1 N 的卸载代理、按 ID 确认触地后两脚各有至少 40 ms 法向力达到体重 10%，再观察连续 100 ms 有向速度达到 0.10 m/s。预告与 edge 比较还要单独核对提前通知前的控制和实测力。')
add()
add('### 外部输入出现差异前是否完全一致')
add()
table(['父','左','右','首次外部差异 ms','共同前缀通过'],pairs)
add('### 两情景规划自检')
add()
out=[]
for i,r in rows:
    c=r['coupled']
    if 'plans_with_different_contacts' not in c:continue
    out.append([i,r['card'],c['coupled_count'],c['common_force_equal'],c['plans_with_different_contacts'],
        c['max_original_ratio'],c['max_mixture_gap'],c['gap_gt_1e_minus4'],*c['solve_ms_p50_p95_p99'],c['solver_gt20ms']])
table(['父','卡','联立求解','共享首力','不同接触表','最坏原行比','最大混合差','差>0.0001','P50 ms','P95 ms','P99 ms','超过20 ms'],out)
add('求解时间按 certificates 中的内层计时，不包含两份问题的构造、后续 WBC 与观测。混合差检验候选解上最大场景成本相对加权成本的差，未证明全局最优性。')
add()
add('## P3 侧载转向')
add()
p,rows=get('P3')
table(['父','状态','目标方向','载荷侧','偏置 rad','实际相位','掩码','已收'],[[i,g['state'],g.get('spec',{}).get('yaw_sign'),g.get('spec',{}).get('load_side'),g.get('spec',{}).get('bias_rad'),g.get('entry',{}).get('kind'),g.get('entry',{}).get('mask_ok'),len(g.get('rows',{}))] for i,g in p])
out=[];stops=[]
for i,r in rows:
    t=r.get('turn',{});short=t.get('fixed4',{});full=t.get('full',{})
    out.append([i,r['card'],r['arm'],r['registered'],r['completed'],short.get('covered'),short.get('signed_yaw_deg') if short.get('covered') else None,
        full.get('signed_yaw_deg') if full.get('covered') else None,full.get('body_forward_m') if full.get('covered') else None,
        full.get('target_axis_m') if full.get('covered') else None,
        full.get('fresh_recovery_ms'),t.get('hold_deg'),r.get('stop')])
    if r.get('unsent_candidate'):
        c=r['unsent_candidate']
        stops.append([i,r['card'],r['arm'],c['after_release_ms'],r['computed_control_ticks'],r['sent_control_ticks'],c['channel'],c['bias'],c['slack']])
table(['父','卡','方法','原过','走满','覆盖4s','4s角度','7.5s角度','随体积分 m','目标轴净程 m','承重后恢复 ms','禁步内转角°','中止'],out)
add('目标角度按照左、右转命令符号统一到 +90°。随体前向积分可能在转圈时累积，目标轴净程另按放行后世界 y 位移乘目标符号核对。后者取最后一拍状态。覆盖不足的里程和角度不补值。')
add()
add('### 送入仿真前被拒绝的控制')
add()
table(['父','卡','方法','放行后 ms','计算拍','下发拍','最小余量通道','该通道偏置 rad','严格余量 rad'],stops)
add('原输入检查拒绝了送达前的候选，不能把该拍写成已执行的机械越限。偏置施加通道与最小余量通道要分开。各分支保留原始停止类别。')
add()
if (base/'P3U_checked.json').exists():
    add('## P3U 的控制口浮点邻值修正')
    add()
    p,rows=get('P3U')
    out=[]
    for i,r in rows:
        c=r.get('unsent_candidate',{})
        out.append([i,r['card'],r['arm'],r.get('encoded_common_prefix'),r.get('encoded_common_steps'),r.get('port_changes'),r.get('max_ulp_check'),
                    r['completed'],r['registered'],c.get('after_release_ms'),c.get('channel'),c.get('slack'),r.get('stop')])
    table(['父','卡','方法','原前缀相同','前缀子步','修正拍数','最大 ULP','走满','原过','新拒绝 ms','通道','严格余量 rad','中止'],out)
    add('P3U 使用新的执行身份，保留 P3 的失败记录。只修正偏置为零的通道、超出量限于 16 个相邻双精度数值，并重新检查候选是否落在原 XML 控制口内。首个补救分支核验了旧拒绝点之前的命令、足力、材料、状态和调度前缀。表中的原始行证明沿用执行器记录，未在本机重解各拍 WBC。详见 [P3U 读数](P3U_checked.json)。')
    add()
add('[P2 与预告读数](P2_checked.json) · [P3 逐支读数](P3_checked.json) · [复核程序](audit_p1.py)')
(base/'P2至P4实测复核.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
