"""Descriptive P14 completion scenarios. Reads the queue, never controls it.

The replay uses only Python 3.10+ and the saved observations. The live collector
additionally requires the D57 project environment and source worktrees.
"""
import argparse
import datetime as dt
import heapq
import importlib
import json
import math
import shutil
import statistics as stats
import time
from collections import Counter, defaultdict
from pathlib import Path

TZ = dt.timezone(dt.timedelta(hours=8))
HOUR = 3600
FINISHED = {'done','not_selected','error','blocked'}
LIMITS = dict(w4=15,j4=15,b4=4,d5=3,w5=4,z5=15,e5=6,l4=5,g4=5,e6=2,h4=3,a5=1,
              d6=2,u5=5,h5=2,c6=2,u6=3,k7=2,b5=3,t5=1,h7=2,k8=1)
# These dates are reporting checkpoints, neither cutoffs nor promises.
CHECKS = ['2026-12-29T05:00:00+08:00','2026-12-30T05:00:00+08:00']
DEST = Path(__file__).resolve().parents[2]/'results/terrain_memory/p14/motion-20261227/audit'


def need(test,why):
    if not test:
        raise ValueError(why)


def stamp(x):
    return dt.datetime.fromisoformat(x).timestamp() if x else 0.


def local(x):
    return dt.datetime.fromtimestamp(x,TZ).isoformat(timespec='seconds')


def cross_edges(lane,row,mods):
    """Cross-worktree conditions and dependencies imposed by admission callbacks."""
    a,*args=row['args']
    b4,j4,u5,b5=(mods[n]for n in ('b4','j4','u5','b5'))
    if lane=='b4':
        if a in ('train','validation'):return b4.prior(j4.TRAIN if a=='train'else j4.VAL)
        if a=='summary':return [b4.evaluate(*pair)for pair in b4.PAIRS]
    if lane=='z5'and a=='pack':
        return [b4.GATE]+[b4.model(mods[lane].CFG['budget'],s)for s in b4.CFG['seeds']]
    if lane=='w5'and a=='wide':return mods[lane].upstream(args[0])
    if lane=='e6'and a=='test':return [mods['e5'].job(args[0])]
    if lane=='h4'and a=='compare':return [mods['g4'].job(*args)]
    if (lane=='a5'and a=='read')or(lane=='d6'and a=='j'):
        n=mods['a5'].BLOCK if a=='read'else 2
        return [j4.job(i,g)for i in range(args[0],args[0]+n)for g in range(4)]
    if lane=='u5'and a=='pack':return [u5.validation(*pair)for pair in u5.PAIRS]
    if lane in ('c6','u6'):
        m=mods[lane]
        if a=='gate':return [u5.PACK]
        if a=='learned':return [u5.panel(args[0])]
        if a=='summary':
            return [m.job(i)for i in m.EXTRA] if lane=='c6'else [m.job(i,True)for i in m.IDS]
    if lane=='b5':
        if a=='gate':return [u5.GATE]
        if a=='fit':return [u5.model(b5.CFG['budget'],args[0])]
        if a=='pack':return [u5.PACK]
        if a=='summary':return [k for k in b5.build()if k!=b5.END]
    if lane=='h7':
        if a=='gate':return [b5.GATE]
        if a=='stress':return [mods['h5'].job(*args)]
        if a=='rule':return [mods['u6'].job(args[0])]
        if a=='learned':return [b5.PACK,b5.job(args[0])]
        if a=='summary':return [mods[lane].job('learned',*g)for g in mods[lane].ids('learned')]
    if lane=='t5'and a=='phase':return [mods['t4'].job(args[0])]
    # E4's three forecast weights are already signed before E5 pack is complete.
    if lane=='e5'and a=='pack':return list(mods[lane].KEYS)
    return []


def collect():
    from p14.common import BASE,PUB,read
    from p14.motion_export import SOURCES
    mods={name:importlib.import_module('p14.'+name)for name in SOURCES}
    need(len(mods['z5'].policy.variants(False))==11 and len(mods['u5'].variants(False))==15,'menu')
    rows={}
    for lane,m in mods.items():
        rev=SOURCES[lane]
        work=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'
        s=read(work/m.LABEL/'status.json')
        reg,digest=m.load()
        need(s['source']==rev and s['registry']==digest and set(reg)==set(s['tasks']),'version '+lane)
        ranked=sorted(reg,key=lambda k:m.priority(reg[k]))
        for i,k in enumerate(ranked):
            r=reg[k]
            d=s['tasks'][k]
            receipt=PUB/'complete'/(k+'.json')
            at=0.
            if d['stage'] in ('done','error')and receipt.is_file():
                at=max(stamp(x['at']) for x in read(receipt)['assets'])
            need(k not in rows,'duplicate id')
            rows[k]=dict(lane=lane,stage=r['args'][0],n=r['positions'],gpu=int(bool(r['cost'][2])),
                         rank=i,deps=sorted(set(list(r['needs'])+cross_edges(lane,r,mods))),
                         state=d['stage'],issue=stamp(d.get('issued')),start=stamp(d.get('started')),
                         end=stamp(d.get('ended')),published=at,physical=d.get('physical')or 0,
                         mib=round((d.get('output_bytes')or 0)/2**20,4))
    need(len(rows)==3481 and sum(v['n']for v in rows.values())==103572,'registry totals')
    for k,r in rows.items():
        need(set(r['deps'])<=rows.keys() and k not in r['deps'],'edge '+k)
        need(r['lane']=='k5'or r['state']not in ('error','blocked'),'new technical exception '+k)
    return dict(now=int(time.time()),free_gib=round(shutil.disk_usage(BASE).free/2**30,2),sources=SOURCES,jobs=dict(sorted(rows.items())))


def selected(r,j,u):
    l,s=r['lane'],r['stage']
    if not j and l=='b4'and s in ('fit','evaluate'):return False
    if not u:
        if l=='u5'and s in ('fit','evaluate'):return False
        if l in ('c6','u6','h7')and s in ('learned','transfer'):return False
        if l=='b5'and s not in ('gate','summary'):return False
    return True


def positions(r,j,u):
    if r['stage']=='online':
        if r['lane']=='z5'and not j:return 11
        if r['lane']=='u5'and not u:return 69
    return r['n']


def group(r):
    return (r['lane'],r['stage'],r['n'])


def observed(jobs):
    groups=defaultdict(list)
    for r in jobs.values():
        if r['state']=='done'and r['start'] and r['end']:
            groups[group(r)].append((max(1.,r['end']-r['start']),r['mib']))
    return {k:(len(v),stats.median(t for t,_ in v),stats.median(b for _,b in v))for k,v in groups.items()}


def unit(r,db,j=True,u=True):
    """Median work in reference slot seconds and generated output in MiB."""
    l,s,n=group(r)
    key=group(r)
    N=positions(r,j,u)
    if key in db and db[key][0]>=3 and (s!='online'or n==N):
        return (*db[key][1:],'median')
    if s=='entry':return (29.,18.,'entry')
    if s=='fit':return (300.,8.,'assumed-fit')
    if s=='evaluate':return (30.,2.,'assumed-read')
    if s=='switch':return (30.,.2,'switch')
    if s=='record':return (100.,.5,'record')
    if n==0:return (8.,1.,'overhead')
    if l=='t5':return (3.3*N,.6*N,'t5')
    if l=='h7'and s=='stress':return (2.2*N,.5*N,'stress')
    # First-order scaling for 60 s routes, including paired references.
    long=(l,s,n)in {('w4','long',12),('l4','matrix',6),('g4','compare',8),('w5','wide',6)}
    if long or l=='w5':
        donor={'w4':('w4','matrix',36),'w5':('w4','matrix',36),
               'l4':('l4','matrix',39),'g4':('g4','compare',36)}[l]
        _,t,b=db[donor]
        f=(7.5 if long else 1.)*N/donor[2]
        return (t*f,b*f,'duration-scaled')
    if l=='z5':
        _,t,b=db['j4','tree',18]
        return (2+t*N/18,b*N/18,'j4-per-arm')
    if l in ('u5','c6','u6','b5','h7'):
        donor={'c6':('c6','rule',69),'u6':('u6','rule',89),'h7':('u6','rule',89),
               'b5':('u5','tree',73),'u5':('u5','tree',73)}[l]
        _,t,b=db[donor]
        return (t*N/donor[2],b*N/donor[2],'cross-arm')
    return (3.*N,1.5*N,'generic')

def percentile(v,q):
    a=sorted(v)
    t=q*(len(a)-1)
    return a[math.floor(t)]*(1.-(t%1))+a[math.ceil(t)]*(t%1)


def service(jobs,db,end,hours):
    beg=end-hours*HOUR
    busy=work=0.
    lag=[];wait=[];done=0;pos=0
    for r in jobs.values():
        a,b=r['start'],r['end']
        if not a:continue
        if beg<a<=end and r['issue']:wait.append(a-r['issue'])
        if beg<b<=end:
            done+=r['state']=='done'
            pos+=r['physical']
            if r['published']:lag.append(max(0.,r['published']-b))
        value=unit(r,db)[0]
        # An open job receives only partial credit. No assumed completion.
        stop=b if b else max(end+1,a+value)
        dt1=max(0.,min(end,stop)-max(beg,a))
        busy+=dt1
        work+=value*dt1/max(1.,stop-a)*(1. if b else .8)
    need(min(busy,work)>0,'empty service window')
    return dict(start=local(beg),end=local(end),hours=hours,done=done,positions=pos,
                occupied=busy/(hours*HOUR),capacity=work/(hours*HOUR),speed=work/busy,
                wait_median_s=stats.median(wait)if wait else None,
                release_median_s=stats.median(lag)if lag else None,
                release_p90_s=percentile(lag,.9)if lag else None)


def remaining(r,now,seconds):
    if r['state']in FINISHED:return 0.
    if r['start']:
        return max(.2*seconds,seconds-max(0.,now-r['start']))
    return seconds


def simulate(todo,finished,caps,capacity,speed):
    """Event-driven work sharing with lane limits and cross-lane dependencies.

    Newly ready work enters an approximate ticket FIFO, at most three per
    submission. Order within a lane follows the source plan. The real W61
    sampler still has independent authority over resources and queue order.
    """
    need(min(capacity,speed)>0,'no service')
    width=max(1,math.ceil(capacity/speed-1e-9))
    children=defaultdict(list);left={};ready=defaultdict(list)
    issued=[];busy={};loads=Counter();gpu=Counter();times={};seq=0
    def offer(k):
        v=todo[k]
        heapq.heappush(ready[v['lane']],(v['rank'],k))
    def submit(k):
        l=todo[k]['lane']
        loads[l]+=1
        gpu[l]+=todo[k]['gpu']
    for k,v in todo.items():
        deps=set(v['deps'])-finished
        need(deps<=todo.keys(),'unknown predecessors '+k)
        left[k]=len(deps)
        for d in deps:children[d].append(k)
        if v['state']in ('running','waiting','submitted'):
            need(not deps,'early submission '+k)
            submit(k)
            if v['start']:busy[k]=v['remaining']
            else:heapq.heappush(issued,(v['issue'],0,k))
        elif not deps:offer(k)
    elapsed=0.
    while len(times)<len(todo):
        # Include slots occupied by submitted-but-not-started requests.
        waiting={todo[k]['lane']for _,_,k in issued}
        for lane in sorted(ready):
            if lane in waiting:continue
            for _ in range(3):
                if not ready[lane]or loads[lane]>=caps[lane]:break
                k=ready[lane][0][1]
                if todo[k]['gpu'] and gpu[lane]>=2:break
                heapq.heappop(ready[lane])
                submit(k)
                seq+=1
                heapq.heappush(issued,(10**11,seq,k))
        while len(busy)<width and issued:
            _,_,k=heapq.heappop(issued)
            busy[k]=todo[k]['remaining']
        need(busy,'queue deadlock')
        work=min(busy.values())
        elapsed+=work/min(speed,capacity/len(busy))
        for k in tuple(busy):
            busy[k]-=work
            if busy[k]>1e-8:continue
            del busy[k]
            times[k]=elapsed
            loads[todo[k]['lane']]-=1
            gpu[todo[k]['lane']]-=todo[k]['gpu']
            for nxt in children[k]:
                left[nxt]-=1
                if not left[nxt]:offer(nxt)
    return times


def project(snapshot,db,w,j,u,mult=1.):
    now,jobs=snapshot['now'],snapshot['jobs']
    todo={};fixed=set();skipped=0;vol=0.;assumed=0.
    for k,r in jobs.items():
        if r['state']in FINISHED:
            fixed.add(k)
            continue
        if not selected(r,j,u):
            need(r['state']=='new','switch conflicts with actual activity')
            fixed.add(k);skipped+=1
            continue
        t,b,where=unit(r,db,j,u)
        work=remaining(r,now,t)
        vol+=b*work/t
        if where!='median':assumed+=work
        todo[k]=dict(r,remaining=work*(1 if where=='median'else mult),units=positions(r,j,u),out_mib=b*work/t)
    times=simulate(todo,fixed,LIMITS,w['capacity'],w['speed'])
    secs=sum(v['remaining']for v in todo.values())
    makespan=max(times.values(),default=0.)
    lane=defaultdict(float);stages=defaultdict(float)
    for k,t in times.items():
        r=todo[k];l=r['lane']
        lane[l]=max(lane[l],t)
        label=l+'.'+r['stage']
        stages[label]=max(stages[label],t)
    # Report compute time and separate release allowance, not a publication guarantee.
    lag=max(0.,w.get('release_p90_s')or 0.)
    def checkin(date):
        remain=[k for k,t in times.items() if now+t>stamp(date)]
        return dict(at=date,remaining=len(remain),positions=sum(todo[k]['units']for k in remain),
                    lanes=sorted({todo[k]['lane']for k in remain}))
    space=snapshot['free_gib']-100.
    first=None
    for k,t in sorted(times.items(),key=lambda item:item[1]):
        space-=todo[k]['out_mib']/1024.
        if first is None and space<0:first=local(now+t)
    return dict(first_capacity_risk=first,pending=len(todo),conditional_skips=skipped,
                pending_fits=sum(int(v['gpu'])for v in todo.values()),
                pending_positions=sum(v['units']for v in todo.values()),out_gib=round(vol/1024,2),
                headroom_gib=round(snapshot['free_gib']-100.-vol/1024,2),
                assumed_slot_h=round(assumed/3600,3),work_h=round(secs/3600,3),
                compute_end=local(now+makespan),compute_h=round(makespan/HOUR,3),
                plus_tail=local(now+makespan+lag),release_allowance_s=round(lag),
                checkins=[checkin(d)for d in CHECKS],
                lanes={l:local(now+t)for l,t in sorted(lane.items())},
                stages={l:local(now+t)for l,t in sorted(stages.items())})


def forecast(snapshot):
    jobs,now=snapshot['jobs'],snapshot['now']
    db=observed(jobs)
    windows=[service(jobs,db,now-h*1800,2)for h in range(9)]
    center=service(jobs,db,now,6)
    stresses={'quick':min(windows,key=lambda w:-w['capacity']),
              'recent':windows[0],'base':center,'slow':min(windows,key=lambda w:w['capacity'])}
    output={}
    for j in (0,1):
        for u in (0,1):
            inconsistent=any((r['state']=='not_selected'and selected(r,j,u))or
                            (r['state']not in ('new','not_selected')and not selected(r,j,u)) for r in jobs.values())
            if inconsistent:continue
            key=f'J{j}U{u}'
            output[key]={name:project(snapshot,db,w,j,u)for name,w in stresses.items()}
            output[key]['unseen_x1.5']=project(snapshot,db,center,j,u,1.5)
    need(output,'no compatible branch')
    src=defaultdict(list)
    for r in jobs.values():src[group(r)].append(r)
    pergroup=[]
    for k,v in sorted(src.items()):
        t,b,where=unit(v[0],db)
        pergroup.append(dict(lane=k[0],stage=k[1],positions=k[2],total=len(v),
                             observations=db.get(k,[0])[0],slot_s=t,mib=b,method=where))
    return dict(snapshot=local(now),free_gib=snapshot['free_gib'],states=Counter(r['state']for r in jobs.values()),
                registry=len(jobs),cases=output,service=stresses,windows=windows,work=pergroup)


def data_text(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,ensure_ascii=False,indent=1)+'\n'


def schedule_md(table):
    def when(s):return s[5:16].replace('T',' ')if s else '—'
    def fmt(v):return f'{v:.2f}'if v is not None else '—'
    def minutes(v):return fmt(v/60.)if v is not None else '—'
    def line(*cells):return '|'+('|'.join(str(c)for c in cells))+'|'
    def gate(k):return k[1]+' / '+k[3]
    cases=table['cases']
    overall=[];pending=[];rates=[]
    stages=[line('检查点',*(gate(k)for k in cases)),line('---',*('---'for _ in cases))]
    for key,c in cases.items():
        b=c['base']
        overall.append(line(gate(key),b['pending'],b['pending_fits'],b['pending_positions'],
            when(b['compute_end']),when(b['plus_tail']),when(c['recent']['compute_end']),
            when(c['quick']['compute_end'])+' 至 '+when(c['slow']['compute_end']),when(c['unseen_x1.5']['compute_end'])))
        def counts(i):
            return ' / '.join(str(c[name]['checkins'][i]['remaining'])for name in ('base','recent','slow'))
        pending.append(line(gate(key),counts(0),counts(1),fmt(b['out_gib']),fmt(b['headroom_gib']),when(b['first_capacity_risk'])))
    for label,name in [
        ('K7 九条从头运行','k7'),
        ('K8 同一坏状态恢复','k8'),
        ('D5 接触几何','d5'),
        ('E5 估计写入','e5'),
        ('E6 限幅核查','e6'),
        ('W4 步态选择','w4.rule'),
        ('U5 训练机会','u5.train'),
        ('C6 规则面板','c6.rule'),
        ('U6 规则面板','u6.rule'),
        ('B4 训练机会','b4.train'),
        ('U5 权重交付或规则退回','u5.pack'),
        ('B5 闭环与汇总','b5'),
        ('H7 独立规则','h7.rule'),
        ('W4 时钟和长程','w4'),
        ('W5 地图覆盖','w5'),
        ('L4 伺服时序','l4'),
        ('G4 支撑几何','g4'),
        ('H4 单包估计','h4'),
        ('H5 估计力矩','h5'),
        ('J4 分叉和汇总','j4'),
        ('A5 自然目标','a5'),
        ('D6 触地与受力','d6'),
        ('Z5 实发','z5'),
        ('U5 实发','u5'),
        ('C6 汇总','c6'),
        ('U6 汇总','u6'),
        ('H7 全部','h7'),
        ('T5 长期记忆','t5'),
    ]:
        area='stages'if '.'in name else 'lanes'
        stages.append(line(label,*(when(c['base'][area].get(name))for c in cases.values())))
    for label,kind in [('六小时','base'),('最近两小时','recent'),('两小时较快','quick'),('两小时较慢','slow')]:
        w=table['service'][kind]
        rates.append(line(label,when(w['start'])+' 至 '+when(w['end']),w['done'],w['positions'],fmt(w['occupied']),
                          fmt(w['capacity']),minutes(w['wait_median_s']),minutes(w['release_p90_s'])))
    template="""# D57 后台任务的条件完工时间

**@@stamp 北京时间测算。** 试验按依赖推进，未写入训练截止。下表给出排期情景，所有时刻为北京时间，小时和分钟只为便于查对算法。拥塞、外部进程、上传异常和存储不足都可能使结果超出范围。

[可重算输入](observations.json) · [逐阶段与逐批输出](completion.json) · [估算程序](../../../../../scripts/p14/time_projection.py) · [合成测试](../../../../../scripts/p14/test_time_projection.py) · [当前实测](README.md) · [工作交接](../../../../../docs/research/20261227-motion/handoff.md)

## 用哪个情景

第一位代表 J4 的 96 个训练起点是否满足 B4 机会和可用时序门槛。第二位代表 U5 的 96 个训练起点是否满足相同门槛。0 为不通过，1 为通过。当某条分支已有明确实发或跳过记录时，排除与之矛盾的情景。主计算结束包括依赖汇总，保留 K5 已知的一个错误和一个阻塞。复算、解释、论文与实体机器人验证另计。

|J / U|尚需作业|其中 GPU 拟合|待运行仿真位置上限|六小时速率推算|再加历史发布滞后|最近两小时速率|较快至较慢情景|非实测工时 ×1.5|
|---|---:|---:|---:|---|---|---|---|---|
@@overall

## 继续观察的两个日期

在北京时间 29 日、30 日各自的 05:00 读取模拟排程中仍未结束的计算数。每一格按六小时、最近两小时、较慢情景排列。零仅代表该排程预计已结束。没有生成未来检查、定时任务或停止命令。

|J / U|12 月 29 日 05:00|12 月 30 日 05:00|输出空间初估 GiB|扣除 100 GiB 后的剩余余量 GiB|仅计算本批输出，首次低于保护线|
|---|---:|---:|---:|---:|---|
@@pending

截点数据盘可用 @@free GiB。上述余量按代表性输出大小累减。没有假设未来会删除文件或外部项目停止写入，也没有扣除尚未发生的外部占用。负数表示按这次盘面，若没有额外回收，即使算力充足也可能在 100 GiB 保护线前排队。正数同样不能保证全批完成。最后一列按六小时速率，假定每项输出到该项完成才一次写入，横线表示模型未触及保护线。这里的计算完成时刻以空间能持续供应为前提。实际工作区另有日志、临时文件、上传中的原件和任务租约所需空间。

## 何时值得看哪些证据

采用六小时平均。这里给出各阶段最后一项的计算时刻，完成情况以签收为准。已经结束或跳过的项在表中记为“—”。

@@stage

## 吞吐是怎样估算的

|速率样本|起止时刻|成功作业|实际位置|平均同时占位|等效工作速率|等候中位 min|发布滞后第 90 百分位 min|
|---|---|---:|---:|---:|---:|---:|---:|
@@work

1. 读取 27 批的冻结登记图、实际签收状态和 P04 时间。以批次、阶段和位置数分组，至少三次完成用耗时与输出量的中位数。按窗口交叠比例把作业折算成完成的参考工作秒，正在运行的作业只计部分工作量。每秒完成的参考工作秒为等效工作速率。排队期间无进展也计入经过时间。
2. 检查 6 小时平均和最近 2 小时，并把最近 6 小时内每隔半小时起算的 9 个两小时窗逐一复算，取等效工作速率最高和最低的两段。用当段的速率和占位数约束后续共享工作。二者是回放出来的不同负载，没有统计覆盖率含义。
3. 尽量重建跨批依赖、各线并发和每次最多三项的发单方式。先保留运行与排队的先后，再按各线优先次序和近似的先入先出策略推进。单线末尾按该线并发上限限制。W61 仍依据实测 CPU、内存、I/O、磁盘及显存准入，实际争用次序无法提前知道。
4. 60 秒路线按 8 秒路线和分支数折算。未见过的实发从 J4、U5、C6 或 U6 等相近阶段按执行臂数换算。未见 GPU 拟合暂按每作业 300 参考秒，单独给出所有非直接实测作业用时增加一半的情形。既有试验不为估时而另行训练。上载尾时采用同一窗口完成且取得回执的作业的历史第 90 百分位，存在右截断。服务中断、积压变化或自动跳过均会改变尾时。

在 D57 开发检出加载实验环境后，用 `python -B -m p14.time_projection` 只读估算。加 `--write` 才更新两个 JSON 文件和本页。已有快照可以在完整检出以 `python -B scripts/p14/time_projection.py --replay` 仅用 Python 标准库核对。更新快照时同时更新交接页，并保留历史提交中的原始时刻。
"""
    for k,rows in [('work',rates),('pending',pending),('overall',overall),('stage',stages)]:
        template=template.replace('@@'+k,'\n'.join(rows))
    return template.replace('@@stamp',when(table['snapshot'])).replace('@@free',fmt(table['free_gib']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true',help='update two audit tables and a Markdown report')
    parser.add_argument('--replay',action='store_true',help='recompute saved forecast without connecting to D57')
    args=parser.parse_args()
    inp=DEST/'observations.json'
    out=DEST/'completion.json'
    need(not(args.write and args.replay),'cannot write during replay')
    snap=json.loads(inp.read_text())if args.replay else collect()
    table=forecast(snap)
    md=DEST/'completion.md'
    if args.write:
        DEST.mkdir(parents=True,exist_ok=True)
        inp.write_text(json.dumps(snap,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
        out.write_text(data_text(table),encoding='utf8')
        md.write_text(schedule_md(table),encoding='utf8')
    if args.replay:
        need(json.loads(out.read_text(encoding='utf8'))==table,'saved replay differs')
        need(md.read_text(encoding='utf8')==schedule_md(table),'page differs')
    print(table['snapshot'],table['states'],'disk GiB',table['free_gib'])
    for n,w in table['service'].items():
        print(n,'slots, reference capacity, end to publication p90',
              round(w['occupied'],2),round(w['capacity'],2),round(w['release_p90_s']or 0.))
    for key,case in table['cases'].items():
        b=case['base']
        print(key,'jobs, fits, positions, GiB',b['pending'],b['pending_fits'],b['pending_positions'],b['out_gib'],
              'compute',b['compute_end'],'quick/base/recent/slow/cost stress hours',
              *(case[n]['compute_h']for n in ('quick','base','recent','slow','unseen_x1.5')))


if __name__=='__main__':
    main()
