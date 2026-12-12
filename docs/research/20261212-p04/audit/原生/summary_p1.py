"""Generate P1 audit tables solely from audit_p1.py output."""
import argparse,csv,json
from pathlib import Path
from statistics import median

def make(d,out):
    def require(test,msg):
        if not test:raise ValueError(msg)
    require(not d.get('legacy'),'use P1 records')
    body=[]
    line=body.append
    ids=['causal_original','postpone_only','reset_transfer_only','guard']
    cards=['short_brake','hidden_hold']
    labels=['原组','仅顺延','仅清斜坡','两者同时']
    names=dict(zip(ids,labels))
    times=dict(zip(cards,['短','长']))
    groups=d['parents'];rows=[];pairs=[];errors=[];prefix=[];entries=[]
    for p in groups:
        pid=int(p['path'][-2:]);sp=p.get('spec',{})
        e=p.get('entry',{})
        entries.append([f'{pid:02d}',sp.get('route'),sp.get('medium'),sp.get('entry'),p['state'],len(p.get('rows',{})),
                       e.get('kind'),e.get('age_ms'),e.get('directed_mean_mps'),e.get('directed_min_mps'),e.get('moving_200ms'),e.get('mask_ok')])
        errors.extend((pid,z) for z in p.get('issues',[]))
        for r in p.get('rows',{}).values():
            chain=r['chain'];hold=r.get('hold',{});post=r.get('post',{})
            row=dict(parent=pid,arm=r['arm'],card=r['card'],route=sp.get('route'),medium=sp.get('medium'),entry=e.get('kind'),
                     success=r['registered'],complete=r['completed'],stop=r.get('stop'),strict=r.get('strict_success'),
                     first_b0_ready_ms=r.get('first_b0_ready_ms'),first_command_ms=r.get('first_command_ms'),first_lift_ms=r.get('first_lift_ms'),
                     two_load_ms=chain['load2_ms'],recovery05=r.get('recovery_05_ms'),recovery10_after_load=r.get('recovery_after_load_10_ms'),
                     speed_before_any_lift=r.get('speed_before_any_lift'),last101_still=r.get('last101_still'),ref_eligible=r.get('ref_eligible'),
                     post_progress_m=r.get('signed_progress_last_sample_m'),after_lift_m=r.get('after_lift_last_sample_m'),max_brake_mm=r.get('max_brake_mm'),
                     fmin_20ms=r.get('end200_min_20ms_N'),foot_support=r.get('end200_4BW10_fraction'),
                     hold_travel_mm=hold.get('foot_travel_1N_mm'),post_travel_mm=post.get('foot_travel_1N_mm'),
                     hold_J=hold.get('absolute_J'),post_J=post.get('absolute_J'),hold_mask=hold.get('mask_match_fraction'),post_mask=post.get('mask_match_fraction'),
                     no_new=chain.get('no_new_actions'),all_bound=chain.get('all_bound'),unbound=len(chain['unbound']),fresh_pair=chain['fresh_pair'],
                     input_margin=r.get('verified_input_margin'),warning=r.get('support_warning_ms'),hard_bad=r.get('hard_ticks'),
                     reported_difference=len(r.get('receipt_mismatches',{})),factor_bad=sum(r['schedule'].get(k,0) for k in ('bad_flags','bad_edits')),
                     premature=r.get('speed_before_any_lift'),first_recovered_after_command=r.get('signed_speed_after_command_ms'))
            rows.append(row)
        for z in p.get('comparisons',[]):
            if z['same_arm']:prefix.append((pid,z));continue
            l,r=p['rows'][z['left']],p['rows'][z['right']]
            delta=z['first_since_fork_ms']
            sizes=z.get('first_replan_delta_magnitude',{})
            pairs.append(dict(parent=pid,card=l['card'],left=l['arm'],right=r['arm'],same_control=z['applied_equal_full'],
                         same_force=z['fz_equal_full'],pair_complete=l['completed'] and r['completed'],
                         transfer_ms=delta.get('transfer_eps1e-9'),contacts_ms=delta.get('mpc_contacts'),feet_ms=delta.get('mpc_feet'),
                         cap_ms=delta.get('mpc_limit'),ref_ms=delta.get('mpc_ref'),firstplan_ms=delta.get('mpc_f0'),
                         max_foot_delta_m_on_first_changed_plan=sizes.get('mpc_feet'),max_horizon_force_N_at_first_change=sizes.get('mpc_f'),
                         max_initial_force_N_at_first_change=sizes.get('mpc_f0'),
                         target_ms=delta.get('target_eps1e-9'),actual_ms=delta.get('actual_ctrl_eps1e-9'),force_ms=delta.get('Fz_eps1e-9'),
                         mechanistic_delta=int(r['strict_success'])-int(l['strict_success']),registered_delta=int(r['registered'])-int(l['registered'])))
    for label,table in [('逐支',rows),('动作首差',pairs)]:
        if not table:continue
        with (out/('P1'+label+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]))
            w.writeheader();w.writerows(table)
    def fmt(v):
        if v is None:return '—'
        if type(v)==bool:return str(int(v))
        if type(v)==float:return f'{v:.4g}'
        return str(v)
    def tab(head,seq):
        def emit(values):line('| '+' | '.join(map(fmt,values))+' |')
        emit(head);emit(['---']*len(head))
        for x in seq:
            require(len(head)==len(x),'table width');emit(x)
        line('')
    def count(z,k):return sum(bool(v.get(k)) for v in z)
    def mid(z,k):
        vals=[v[k] for v in z if v.get(k) is not None]
        return median(vals) if vals else None
    line('# P1 原生回执独立复核')
    line('')
    line(f"只读截面 {d['captured']}。路径 `{d['root']}`。计划 8 父、64 支，已读 {len(rows)} 支，原登记通过 {count(rows,'success')} 支。{len(errors)} 条读取或身份错误。")
    line('')
    line(f"长短卡已经有 {len(prefix)} 组可读取，观测到不同外部信号且此前前缀完整相同的有 {sum(z['prefix_pass'] for i,z in prefix)} 组。计划 32 组。长短时长同时有记录才进入比较。分支间时间按开始拍对齐，实测足力的第 0 个样本对应开始后 0.2 ms。")
    line('')
    line(f"实际检测到 {sum(v['factor_bad'] for v in rows)} 拍因素开关或动作编辑差异，{sum(v['reported_difference'] for v in rows)} 处原评分字段与复核不同。以下统计保留未完成的实验，未观察结果不填为成功。")
    line('')
    line('## 实测入停资格')
    line('')
    tab(['父','方向','指定材质','指定相位','状态','已读','实测相位','距前摆 ms','均速 m/s','最低 m/s','逐拍达标','掩码匹配'],entries)
    line('均速与最低速度取入停前 100 个控制拍沿指令方向的 x 速度，逐拍达标为全部 ≥0.05 m/s。入口材质是分叉时的材料布尔量，不能代表整段。')
    line('')
    line('## 原登记与实际动作')
    line('')
    data=[]
    for c in cards:
        for arm in ids:
            z=[r for r in rows if r['arm']==arm and r['card']==c]
            if not z:continue
            data.append([times[c],names[arm],len(z),*[count(z,k) for k in ('complete','success','strict','all_bound','fresh_pair','last101_still','premature')],sum(v['unbound'] for v in z)])
    tab(['卡','方法','已读','走满','原过','另核','无未绑定','新双承重','末窗静止','速度先过','默认步次数'],data)
    line('“另核”沿用完整区间、原容差计数、无新违规动作和严格输入余量，另核每次起摆的命令归属。要求前两对角新摆均有放行后提交、每足 4 ms 卸载代理、按事件 ID 绑定的落脚后每足 ≥10% 体重连续 40 ms。第二次承重后须沿目标方向 ≥0.10 m/s 连续 100 ms，净进度及首摆后进度均至少 100 mm。位移按最后一个控制拍交叉复算，有 2 ms 边界误差。长停另核参考可行和放行前 101 拍机身静止。短停不按长停静止判。')
    line('')
    line('“速度先过”表示从放行开始按原 0.05 m/s 持续 100 ms 记达标，但该时点早于首次新起摆或始终没有首摆。原登记还有其他条件，不据这一列单独断言原成功标签出错。')
    line('')
    line('## 分段代价')
    line('')
    data=[]
    for c in cards:
        for arm in ids:
            z=[r for r in rows if r['arm']==arm and r['card']==c and r['complete']]
            if not z:continue
            data.append([times[c],names[arm],len(z),*[mid(z,k) for k in ('fmin_20ms','hold_travel_mm','hold_J','post_progress_m','post_J','hold_mask','post_mask')]])
    tab(['卡','方法','走满数','最弱足 N','禁步带载积分 mm','禁步 J','4 s 进度 m','4 s 功 J','禁步材质匹配率','复步材质匹配率'],data)
    line('仅在走满者中取各项中位数，不用于缺失样本间的优劣推断。最弱足取末 200 ms 各足各 20 ms 非重叠窗均值的最小值。带载积分对法向力 ≥1 N 的足底水平速度模求和积分。绝对机械功按 5 kHz 下各关节速度与实际扭矩乘积的绝对值积分。')
    line('')
    line('## 因素是否传至执行')
    line('')
    data=[]
    for l,r in [('causal_original','postpone_only'),('causal_original','reset_transfer_only'),('postpone_only','guard'),('reset_transfer_only','guard')]:
        z=[v for v in pairs if v['left']==l and v['right']==r]
        if not z:continue
        data.append([names[l],names[r],len(z),count(z,'same_control'),count(z,'same_force'),*[sum(v[k] is not None for v in z) for k in ('contacts_ms','firstplan_ms','actual_ms','force_ms')],sum(v['registered_delta']==1 for v in z),sum(v['registered_delta']==-1 for v in z)])
    tab(['左','右','同父同卡','命令相同','足力相同','计划接触变','计划首力变','实际命令变','实际力变','仅右过','仅左过'],data)
    line('“相同”严格逐值且长度一致。“变”在共有观察窗内逐拍比较，数值列阈值为 10⁻⁹，掩码直接比较。因提前停止或极小浮点差，两列相加可能不等于总数。父内时长与多种方案不可当成独立重复。')
    line('')
    line('### 仅清斜坡和两者同时的首个差异')
    line('')
    tab(['父','卡','计划接触','预测足位置','力上限','参考','计划首段力','执行命令','实测足力','转移比例'],[[f"{x['parent']:02d}",times[x['card']],*[x[k] for k in ('contacts_ms','feet_ms','cap_ms','ref_ms','firstplan_ms','actual_ms','force_ms','transfer_ms')]] for x in pairs if x['left']=='reset_transfer_only' and x['right']=='guard'])
    line('本表相对禁步开始，以 ms 计。计划各量取两种方法共同重规划时刻。预测位置可以在计划接触布尔量改变前发生差异。')
    line('')
    line('## 逐支恢复次序')
    line('')
    tab(['父','卡','方法','提交','首摆','二次承重','原速度确认','承重后速度确认','原过','另核','终止'],[[f"{x['parent']:02d}",times[x['card']],names[x['arm']],*[x[k] for k in ('first_command_ms','first_lift_ms','two_load_ms','recovery05','recovery10_after_load','success','strict','stop')]] for x in rows])
    line('时刻以放行边沿为 0，单位 ms。缺失表示无事件或无法观察。详细记录见 [逐支 CSV](P1逐支.csv)、[动作首差](P1动作首差.csv)和[信号证据摘要](P1_checked.json)。')
    if errors:
        line('')
        line('## 待复核')
        for i,e in errors:line(f"- {i:02d} {e.get('branch','')} {e['error'].splitlines()[-1]}")
    (out/'P1实测复核.md').write_text('\n'.join(body)+'\n',encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('results',nargs='?',type=Path,default=Path(__file__).with_name('P1_checked.json'))
    path=parser.parse_args().results
    make(json.loads(path.read_bytes()),path.parent)
