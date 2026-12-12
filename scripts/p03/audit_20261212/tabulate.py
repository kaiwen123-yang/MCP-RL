"""Regenerate the reference tables using compact evidence only."""
from pathlib import Path
from collections import Counter
from statistics import median
import json,csv
base=Path(__file__).resolve().parent
D=json.loads((base/'native_rows.json').read_bytes())
H=json.loads((base/'horizon_rows.json').read_bytes())
G=D['groups']
assert not any(g['errors'] for g in G)
def rows(t):
    return [dict(x,parent=g['spec']['parent'],case=g['spec']['case'],route=g['spec']['route'],protocol=t)
            for g in sorted(G,key=lambda g:g['key']) if g['key'].startswith(t) for x in g['rows']]
r1,r2,r3=map(rows,('R1','R2','R3'))
def statistics(rs):
    assert rs
    return [len(rs)]+[sum(bool(r[k]) for r in rs) for k in ('completed','registered','two_loads','joint','linked_joint','before200_moving')]+[sum(bool(r[k]['still']) for r in rs) for k in ('end100','end200')]+[sum(bool(r[k]) for r in rs) for k in ('strict','quality','linked_quality','negative_ctrl_ticks')]
def match(row,**kwargs):
    return all(row[k]==v for k,v in kwargs.items())
def filt(rows,**kwargs):return [r for r in rows if match(r,**kwargs)]
def pick(rows,**kwargs):
    out=filt(rows,**kwargs);assert len(out)==1
    return out[0]
def mdrow(seq):return '| '+' | '.join(map(str,seq))+' |'
body=[]
def line(s=''):
    body.append(s)
def table(head,data):
    line(mdrow(head));line(mdrow(['---']*len(head)))
    for row in data:
        assert len(row)==len(head)
        line(mdrow(row))
    line()

line('# 原生停走逐表复算')
line()
line(f'本地复核读取 D57 服务器已落盘的子结果。轨迹截面 {D["captured"]}，独立 MPC 计划截面 {H["capture"]}。两次扫描均未启动物理、训练或评分队列。每个分支对应一次执行或一次已记录的终止。R3 的两条原组取自 R1，另有六条新后缀。')
line()
table(['批次','预登记','阻断','已读','已派发父尚缺子结果','物理步数（仅分支）','硬约束原记录行','超原容差拍','独立执行序列哈希数'],[[t,limit,blocked,len(rr),limit-blocked-len(rr),f"{sum(r['steps'] for r in rr):,}",f"{sum(r['hard_rows'] for r in rr):,}",sum(r['bad_ticks'] for r in rr),len(set(r['execution'] for r in rr))] for rr,t,limit,blocked in [(r1,'R1',648,81),(r2,'R2',96,8)]])
line('R1 父 07、13、19 阻断，R2 父 05 阻断。R1 各执行臂计划 24 个父，R2 各时长与执行臂计划 12 个父。阻断单列，未给成功或失败标签。相同的执行哈希对应相同的关节命令、足力和轨迹字段，不证明其余内部状态一致。')
line()
table(['批次','父','原生进程记录','已读子结果','未收结果'],[[g['key'][:2],g['key'][-2:],g['state'],len(g['rows']),{'R1':27,'R2':8}[g['key'][:2]]-len(g['rows'])] for g in G if g['state']!='complete' and not g['key'].startswith('R3')] or [['全部已派发父','—','complete','见上表',0]])
line('## 读表规则')
line()
line('各列独立计数，均以该行已读数为分母。一组父内多时长、多动作和多控制臂共享状态，不作独立重复。')
line()
line('- **原过** 沿用原登记成功标签。**双承重** 复核放行后头两次不同对角起摆的命令匹配与最少 70 ms 间隔，落足前各足连续 21 个 5 kHz 点低于 1 N，按触地事件 ID 绑定后连续 201 个点各足至少 10% 体重。')
line('- **联合** 同时满足原过、共同前缀、双承重和放行后净推进至少 100 mm。**全链** 另核到结束的每一次新起摆，在上次起摆后到本次之间须有且仅有一次同腿对提交，至少相隔 35 个控制拍。未发生起摆的末次提交不判为错误。与 R2 原注册审核比对时，全链对应其更严格的 joint 字段，联合对应 R1 次级代价表的同名字段。')
line('- **在动** 要求禁步前 100 拍平面速度模均 ≥0.05 m/s，方向另查。**停100/200** 使用放行前 50/100 拍平面速度模 ≤0.05 m/s 且角速度模 ≤0.35 rad/s。**停复** 需联合、在动、停200、第二次承重后连续 51 拍有向速度 ≥0.10 m/s。R1 角速度取轨迹中 float32 本体系量，R2 取 float64 世界系量，均比较三轴范数。')
line('- **四足** 在停复上增加放行前 1,000 个物理采样，每足 ≥10% 体重。**再核** 需四足、全链且所有已送达控制口的命令都在 XML 严格边界内。**负余量** 列计至少有一拍已送达命令余量为负的分支数，低于机器舍入尺度的差异也计入。此处按控制口浮点值检查，未推断实际关节越限。')
line('- 原过保留原定义。全链、停复、四足、再核均为本次离线诊断。四足尤其依赖任务定义，不能作为所有停姿的普遍标准。')
line()
head=['组别','臂','已读','走满','原过','双承重','联合','全链','在动','停100','停200','停复','四足','再核','负余量']
for label,rr,variants,arms in [('R2',r2,['short','long'],['original','edge','guard','oracle']),('R1',r1,['quick','protect','lateral'],['original','reference','clock','both','yaw','cautious','load','forecast','lag40'])]:
    line('## '+label+' 逐臂')
    line()
    table(head,[[v,a]+statistics(filt(rr,variant=v,arm=a)) for v in variants for a in arms if filt(rr,variant=v,arm=a)])
    if label=='R2':
        line('### R2 各方向与两种时长')
        line()
        table(head,[[d+' '+v,a]+statistics(filt(rr,route=d,variant=v,arm=a)) for d in ['forward','reverse','return'] for v in variants for a in arms if filt(rr,route=d,variant=v,arm=a)])
    term=Counter(r['termination'] for r in rr if r['termination'])
    bad=[r for r in rr if r['broken']]
    line('### '+label+' 终止及命令链')
    line()
    table(['停止原因','数量','父编号及分支数'],[[k,v,', '.join('%02d × %d'%(j,n) for j,n in sorted(Counter(r['parent'] for r in rr if r['termination']==k).items()))] for k,v in term.items()])
    assert all(e['b0_modes']==[None,None] for r in bad for e in r['broken'])
    line(f"放行后共 {sum(r['post_lifts'] for r in rr)} 次起摆。{len(bad)} 条分支共 {sum(len(r['broken']) for r in bad)} 次起摆未找到对应命令，两脚在 b0-swings.json 中的 mode 均为 null。其中 {sum(r['registered'] for r in bad)} 条分支原登记通过。去除完全相同的命令、足力和轨迹序列后仍有 {len(set(r['execution'] for r in bad))} 种。")
    line()
    table(['父','分支','原过','首个缺口为第几摆','放行后 ms','腿','两次起摆间提交数','该拍有活动动作','交接门满足'],[['%02d'%r['parent'],r['name'],int(r['registered']),b['index'],b['ms'],'+'.join(b['legs']),b['num_commands'],int(b['decision_active']),int(b['ready'])] for r in bad for b in r['broken'][:1]])
    if label=='R1':
        line('### R1 附加判断改变了多少执行')
        line()
        arr=[]
        for arm in ['load','forecast','lag40','cautious']:
            pairs=[(r,pick(r1,parent=r['parent'],variant=r['variant'],arm='both')) for r in filt(r1,arm=arm)]
            arr.append([arm,len(pairs),sum(r['deferred']>0 for r,q in pairs),sum(r['execution']==q['execution'] for r,q in pairs),sum(r['registered']!=q['registered'] for r,q in pairs)])
        table(['与 both 比较','配对数','触发延迟','轨迹、足力与命令逐值相同','原成功标签改变'],arr)
        bounds=[r for r in r1 if r['termination']=='pre_step_bounds']
        line('执行前输入被拒的最小余量所在通道为 '+', '.join(f'{k} × {v}' for k,v in Counter(r['worst_actuator'] for r in bounds).items())+'。其中 '+str(sum(r['worst_bias']==0 for r in bounds))+' 个通道没有直接施加偏置。')
        line()

line('## R2 同父可比性')
line()
groups=sorted([g for g in G if g['key'].startswith('R2')],key=lambda g:g['key'])
assert all(len(set(r['pre_hash'] for r in g['rows']))==1 for g in groups)
assert all(len(set(r['pre_hash'] for r in g['rows'] if r['variant']==v))<=1 for g in G if g['key'].startswith('R1') for v in ['quick','protect','lateral'])
line(f"R2 {sum(sum(g['checks'].values()) for g in groups)} / {sum(len(g['checks']) for g in groups)} 组已有短长对通过前缀对比。原组、edge、guard 对比到短停放行前，oracle 对比到短停首次预告前。检查对象为映射控制、5 kHz 足力、任务轨迹、载荷转移比例。此实验没有遍历所有可能泄漏途径。")
line()
def cell(g,k):
    row=g['first_diff'].get(k)
    return '待收' if row is None else '相同' if row[0] is None else '%g / %g'%tuple(row)
ks=['short-edge','long-edge','short-guard','long-guard','short-oracle','long-oracle']
table(['父']+ks,[[g['key'][-2:]]+[cell(g,k) for k in ks] for g in groups])
line('各格为相对同一时长 original 的首次控制命令差异 / 足力差异，单位 ms，相对实际放行时间。相同表示所见共同前缀没有差异。')
line()
line('## R2 低偏航四臂配对')
line()
low=[r for r in r2 if r['route']!='return']
terms=[('first_lift',1,'首次起摆 ms'),('load2_ms',1,'第二次承重 ms'),('recovered_ms',1,'有向恢复 ms'),('observed_progress',1000,'4 s 进度 mm'),('hold_1N_mm',1,'禁步足底积分 mm'),('tail_J',1,'末200 ms 机械功 J'),('hold_J',1,'全禁步机械功 J'),('post_J',1,'放行后机械功 J'),('post_1N_mm',1,'放行后足底积分 mm'),('post_peak_N',1,'放行后单足峰力 N')]
arr=[]
for v in ['short','long']:
    for a in ['edge','oracle']:
        ps=[(r,pick(low,parent=r['parent'],variant=v,arm=a)) for r in filt(low,variant=v,arm='guard')]
        assert len(ps)==8
        for k,scale,title in terms:
            diff=[scale*(g[k]-b[k]) for g,b in ps]
            fmt=lambda x:f'{x:.4f}'
            arr.append([v,a,title,fmt(median(diff)),fmt(min(diff)),fmt(max(diff)),sum(v<0 for v in diff),sum(v>0 for v in diff)])
table(['时长','对照','指标','guard 减对照的配对中位数','最小值','最大值','负差父数','正差父数'],arr)
line('只比较预先按方向定义的 8 个低偏航父。足底积分按 5 kHz 下每足法向力至少 1 N 时的足底水平速度模累加。速度为仿真足底几何点子步初始值，法向力为该子步接触反馈。禁止将其解释为直接测得的材料损伤。')
line()
line('## MPC 预测与实际')
line()
table(['父','方向','方法','重规划数','当拍四足、75 ms 后两足','75 至 100 ms 实测四足持续 ≥10% 体重的次数','预测卸载足实测最低 N','预测卸载足计划法向力绝对峰值 N','在长停记录中符合末 200 ms 联合静止与四足条件的截点 ms'],[['%02d'%r['parent'],r['route'],r['arm'],r['n'],r['now4later2'],r['all4_measured_10BW'],f"{r['min_actual_N']:.3f}" if r['min_actual_N'] is not None else '—',f"{r['max_abs_planned_N']:.2e}" if r['max_abs_planned_N'] is not None else '—',', '.join(f'{a}–{b}' for a,b in r['hold']['xywf']) or '无'] for r in H['rows']])
line('MPC 取长停放行前 [−800, −400) ms 已记录的计划。最后一列只在未打断原长停的前缀上移动截点，按进入禁步后的时间计，步长 2 ms。每个父内的 20 次计划属于重复测量。')
line()
line('## R3 的短暂支撑缺失信号能否推广')
line()
line('事后提出的规则。从放行后 800 ms 开始，按 5 kHz 实测法向力计数，连续 21 个点少于两只足承受至少 1 N 即记一次。使用首次达到 4 ms 时的确认时刻，不反推起点。提前结束与走满只按原分支终止记录区分。“误报”表示有该现象但轨迹走满，不意味着没有其他问题。')
line()
arr=[]
for t,rr in [('R1',r1),('R2',r2)]:
    for d in ('all','forward','reverse','return'):
        z=[x for x in rr if d=='all' or x['route']==d]
        stops=[x for x in z if not x['completed']]
        hits=[x['warning_lead_ms'] for x in stops if x['warning_lead_ms'] is not None]
        ok=[x for x in z if x['completed']]
        arr.append([t,d,len(z),len(stops),len(hits),len(ok),sum(x['warning_after800_ms'] is not None for x in ok),
            sum(x['warning_exposure_ms']<4.2 for x in z),f'{min(hits):.1f}–{max(hits):.1f}' if hits else '—'])
table(['批次','方向','已读','提前结束','结束前有告警','走满','走满也告警','窗口不足','命中时提前量 ms'],arr)
line('未在这些试验中实际使用报警改变动作。方向、故障类别、重复轨迹和父内相关都会影响判断。不能将告警当作导致中止的原因。')
line()
line('## 文件身份')
line()
table(['批次','执行程序 SHA-256'],[[k,v] for k,v in D['scripts'].items()])
line('详细证据定位见 [native_rows.json](native_rows.json) 与 [horizon_rows.json](horizon_rows.json)。每行保留父与子结果、原始信号摘要，原件保留在项目执行树或已核验发布卷。')
line()
target=base/'原生逐表.md'
target.write_text('\n'.join(body),encoding='utf8')
with (base/'原生逐支.csv').open('w',encoding='utf-8-sig',newline='') as f:
    out=[]
    for x in r1+r2:
        r={k:x[k] for k in ['protocol','parent','case','route','name']}
        for k,v in x.items():
            if k=='profile':continue
            if isinstance(v,dict):r.update({k+'_'+a:b for a,b in v.items()})
            elif isinstance(v,list):r[k]=json.dumps(v,separators=(',',':'))
            else:r[k]=v
        out.append(r)
    writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in out for k in r)))
    writer.writeheader();writer.writerows(out)
print(target,D['captured'],len(r1),len(r2))
