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
def late(p):
    data=[]
    for i,g in p:
        for x in g.get('rows',{}).values():
            w=x.get('terminal_window',{})
            if not x['completed'] or w.get('control_ticks')!=2000 or w.get('lifts_in_window')!=0:continue
            data.append([i,x['card'],x['arm'],w['last_lift_ms'],w['no_active_ticks'],w['ramp_complete_ticks'],w['observed_four'],
                    w['stance_confirmed_four'],w['opportunities'],w['reference_xy'][1],w['observed_xy'][1],min(w['mean_force_N'])])
    if not data:return
    add('### 走满但末 4 s 无起摆')
    add()
    table(['父','卡','方法','最后起摆 ms','空闲拍','转移已满拍','四足观测拍','前拍四足确认','可提交拍','y 参考均速','y 实速','最小足均力 N'],data)
    add('末 4 s 共 2,000 个控制拍。四足瞬时观测、上拍四足确认和无活动选项需同时满足，才有可能获得新的提交机会。')
    add()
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
add('### 同一父与场景的规划和执行首差')
add()
effects=[]
for i,g in p:
    for c in g.get('comparisons',[]):
        left=g['rows'][c['left']];right=g['rows'][c['right']]
        if left['card']!=right['card']:continue
        if {left['arm'],right['arm']} not in ({'guard','hold_horizon'},{'hold_horizon','shared_control_two_outcomes'},
                {'hold_horizon','stand_restart'},{'edge','notice50'}):continue
        v=c['first_since_fork_ms']
        effects.append([i,left['card'],left['arm'],right['arm'],*[v.get(k) for k in ('mpc_contacts','mpc_feet','mpc_f0','actual_ctrl_eps1e-9','Fz_eps1e-9')]])
table(['父','卡','左','右','预测接触','预测足位','计划首力','实际命令','实测足力'],effects)
add('单位 ms，相对于禁步开始。两臂比较已发布的预测，C 对外采用保持侧的计划，另一侧另见共享首力核验。数值首差使用绝对阈值 10⁻⁹，空白表示共有记录内未观测到。')
add()
add('### 同父同臂的实测侧向扰动')
add()
out=[]
for i,g in p:
    for c in g.get('comparisons',[]):
        if 'disturbance' not in c:continue
        v=c['disturbance']
        out.append([i,g['rows'][c['left']]['arm'],c['prefix_pass'],v['complete_hold'],v.get('peak_displacement_mm'),v.get('terminal_displacement_mm'),
            v.get('peak_roll_pitch_deg'),v.get('peak_yaw_deg'),v.get('peak_v_mps'),v.get('post_pulse_still_confirmation_ms')])
table(['父','方法','同前缀','完整持停','平面峰差 mm','末平面差 mm','倾角峰差°','航向峰差°','实际峰速 m/s','扰动后静止确认 ms'],out)
add('只在同一方法的长停无扰和长停加扰之间配对，从实际脉冲开始量至放行前最后一个共有观测。位置和姿态差是相对无扰轨迹的偏移。确认时间从脉冲结束开始数，取首次连续 101 个控制拍平面速度模 ≤0.05 m/s 且三轴角速模 ≤0.35 rad/s 的末拍。')
add()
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
out=[]
for i,r in rows:
    c=r['coupled']
    if 'attempts' not in c:continue
    out.append([i,r['card'],c['attempts'],c['go_worse_attempts'],c['coupled_count'],c['go_worse_final'],c['final_weight_in_1_over_1024'],*c['final_go_minus_hold_cost']])
table(['父','卡','内层尝试','放行更贵','联合规划','末次放行更贵','末次持停权重 1/1024','末差最小','末差中位','末差最大'],out)
add('差值取同一候选解上的放行成本减持停成本。二分的末次权重与代码最终实际选用的权重可能不同。末差始终为正只提示放行情景可能主导，需另解原矩阵才能确定是否只解单情景就够。')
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
late(p)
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
    late(p)
if (base/'P3F_checked.json').exists():
    add('## P3F 原先没有运行过的同父位置')
    add()
    p,rows=get('P3F')
    data=[]
    for i,r in rows:
        turn=r.get('turn',{}).get('full',{});reject=r.get('unsent_candidate',{})
        data.append([i,r['card'],r['arm'],r.get('port_changes'),r['completed'],r['registered'],turn.get('body_forward_m') if turn.get('covered') else None,
            turn.get('target_axis_m') if turn.get('covered') else None,reject.get('channel'),reject.get('slack'),r.get('stop')])
    table(['父','卡','方法','修正拍','走满','原过','随体积分 m','目标轴 m','拒绝通道','余量 rad','中止'],data)
    add('P3F 仅覆盖原先未发的同父分支。它和 P3U 共享新的编码规则。原始 P3 的中止不被后续结果替换。详见 [P3F 逐支记录](P3F_checked.json)。')
    add()
    late(p)
    add('### 对原 48 个位置的覆盖')
    add()
    ledger={};repeats=[]
    for group in ('P3','P3U','P3F'):
        source=json.loads((base/(group+'_checked.json')).read_bytes())
        for g in source['parents']:
            for key,r in g.get('rows',{}).items():
                k=(g['spec']['parent'],key)
                if k in ledger:
                    assert group=='P3U' and g['spec']['original_failed']==key
                    repeats.append((k,r));continue
                ledger[k]=(group,r)
    add(f"原 48 个任务位置已有 {len(ledger)} 个被实际触达。额外 {len(repeats)} 条是修正后另起身份重建的已拒绝任务，保留共同前缀复算。未混算各代成功率。")
    add()
add('[P2 与预告读数](P2_checked.json) · [P3 逐支读数](P3_checked.json) · [复核程序](audit_p1.py)')
(base/'P2至P4实测复核.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
