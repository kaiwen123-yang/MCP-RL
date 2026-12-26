"""Sensitivity to missing motion capture and leg-clock decomposition at 500 Hz."""
from .common import *
from . import j3,j2,g2,gait_metrics as gm,go2_cdr as cdr
from pathlib import Path
import numpy as np
LABEL='P14G3';D=W/LABEL;GPU=False
PREFIX='P04-dev-PX14G3-'
PLAN=ROOT/'experiments/terrain_memory/p14/g3-protocol.json'
REG=PLAN.with_name('g3.json');CFG=read(PLAN);SCOPE=CFG['scope']
END=PREFIX+'summary'
SRC=BASE/('MCP-RL-p04-'+CFG['G2'][:12])/'work/p04'
BIG=BASE/('MCP-RL-p04-'+CFG['W2'][:12])/'work/p04/P14W2/latest.json'
def build():
    rows={}
    for k in range(1,10):add(rows,PREFIX+'local-'+str(k),'report',['local',k],0,ram=3,disk=2)
    for i in j3.IDS:add(rows,PREFIX+'clock-'+str(i),'report',['sim',i],0,ram=1,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(protocol=sha(PLAN),G2=CFG['G2'],length=g2.RAW.stat().st_size)
def verify(t):check(t==dict(t,**binding()),'G3')
def await_inputs(t):
    check(sha(g2.RAW)==CFG['sha256'] and len(j2.signed(SRC,CFG['G2'],g2.END)['real'])==594,'G2')
def priority(r):return r['args']
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    return len(active)<min(4,18-len(read(BIG).get('active',[])))
def local_bag(bag,first):
    origin=max(t[0]for t,_ in bag);end=min(t[-1] for t,_ in bag)
    grid=np.arange(origin,end,10_000_000,dtype='i8')
    arrays=[];valid=[]
    for (t,v),gap in zip(bag[1:],(5.,5.,5.,20.)):
        i,u=cdr.nearest(t,grid)
        valid.append(np.isfinite(v[i]).all(1)&(u<=gap));arrays.append(v[i])
    j,imu,c,g=arrays
    ok=np.logical_and.reduce(valid)
    past={round(row['start']*100):row for row in first['windows']}
    rows=[]
    check(len(grid)//200==len(first['invalid_intervals'])+len(past),'clock anchors')
    for st in range(0,len(grid)-199,200):
        q=slice(st,st+200)
        r=dict(trial=first['trial'],terrain=first['terrain'],gait=first['gait'],start=st*.01,
          G2=st in past,joint_only=bool(valid[0][q].all()),four=bool(ok[q].all()),max_missing=[int(sum(~a[q]))for a in valid])
        if r['joint_only']:
            r.update(gm.cyclic(j[q,2:12:3]))
            r['joint_speed_rms']=float(np.mean(j[q,12:24]**2)**.5)
        if r['four']:
            r.update(gm.support(c[q],np.array(first['threshold']),g[q,5:9].astype(bool)))
            r['rp_rate_rms']=float(np.mean(np.sum(imu[q,4:6]**2,axis=1))**.5)
            r['yaw_abs_mean']=float(np.mean(np.abs(imu[q,6])))
        if st in past:
            check(r['four']and all(r[k]==past[st][k] for k in ('knee_hz','duty','mismatch','rp_rate_rms')),'G2 repeat')
        rows.append(r)
    return dict(segments=rows)
def local(k,out):
    a=j2.signed(SRC,CFG['G2'],g2.PREFIX+'reference-'+str(k))
    q=cdr.read_trial(g2.RAW,k,out,handler=lambda v:local_bag(v,a))
    check(q['crc32']==a['crc32'],'bag identity')
    return dict(segments=q['segments'])
def episodes(x):
    return np.flatnonzero(np.diff(np.r_[0,x,0].astype(int))).reshape(-1,2)
def timing(events,loads,hist,start=0,end=None):
    end=len(events) if end is None else min(len(events),end)
    if end<=start:return dict(reached=False,ticks=0)
    check(len(events)==len(loads)==len(hist)and np.isin(hist[:,2],[0,1]).all(),'history')
    idx=np.arange(len(events));diag=hist[:,2].astype(int)
    # Test the currently proposed pair against all three raw ticks (even when the proposed diagonal changes).
    B=149.17486248
    okay=[]
    for d in range(2):
        y=loads[:,[d,3-d]].astype('f8')
        v=y.min(1)>=.1*B
        okay.append(np.r_[False,False,v[2:]&v[1:-1]&v[:-2]&(y[2:].sum(1)>=.65*B)])
    actual=np.array(okay).T[idx,diag]
    q=slice(start,end);t=end-start
    lift=events[q,1]>0;air=events[q,3:7]>0
    permits,measured,planned,ready,due=(hist[q,6:11]>.5).T
    wait=due&~lift
    count=lambda mask:int(mask.sum())
    x=dict(reached=True,ticks=t,lifts=count(lift),late=count(wait),actual_possible=count(wait&actual[q]),
       late_unloaded=count(wait&~actual[q]),released_unloaded=count(lift&~actual[q]),sat=count(events[q,0]>0),
       waiting_sat=count(wait&(events[q,0]>0)),swing_ticks=count(air),stance=count(~air))
    check(not np.any(lift&~due),'premature')
    residual=wait.copy()
    for k,u in [('ready',ready),('plan',planned),('load',measured),('permit',permits)]:
        x['failed_'+k]=count(wait&~u)
        x['first_'+k]=count(residual&~u);residual&=u
    x['first_other']=count(residual)
    check(x['late']==sum(v for k,v in x.items()if k.startswith('first_')),'partition')
    x['only_veto_loaded']=count(wait&~permits&measured&planned&ready&actual[q])
    for f in (10,15,20):
        loaded=loads[q]>=f
        x[f'load_{f}']=count(loaded)
        x[f'missed_{f}']=count(~loaded&~air)
        x[f'early_{f}']=count(loaded&air)
        x[f'missed_wait_{f}']=count(~loaded&~air&wait[:,None])
    n=episodes(wait)
    spans=np.diff(n,axis=1).reshape(-1)*2
    gaps=np.diff(np.flatnonzero(lift))*2
    x.update(bouts=len(spans),wait_lengths_ms=spans.tolist(),max_wait_ms=int(spans.max(initial=0)),lift_intervals_ms=gaps.tolist(),
       median_half_ms=float(np.median(gaps))if len(gaps)else None,censored_last=bool(wait[-1]),
       double_diagonal_miss=count(((loads[q]<15)&~air).sum(1)>=2))
    return x
def sim(i):
    key=j3.extra(i);fixed=j2.signed(g2.OLD,CFG['J3'],key)
    rows=[]
    for t in fixed['arms']:
        f=g2.OLD/(j3.job(i)if t['borrowed']else key)/(t['key']+'.npz')
        check(sha(f)==t['trajectory_sha256'],'fixed source')
        with np.load(f)as q:
            history=q['history'];events=q['events'];loads=q['loads']
            for label,start in [('running',1600),('G2',2000)]:
                timeline=timing(events,loads,history,start if label=='running'or len(events)==3000 else len(events))
                rows.append(dict(parent=i,key=t['key'],stage=t['stage'],variant=t['variant'],field=t['field'],
                        strict=t['qualified'],stop=t['stop'],slice=label,**timeline))
    return dict(rows=rows)
def report():
    from . import s
    rows=[];segments=[]
    for key in build()[END]['needs']:
        x=s.get(key);rows.extend(x.get('rows',[]));segments.extend(x.get('segments',[]))
    check(len(rows)==1920 and len(segments)==1023 and sum(v['G2']for v in segments)==594,'coverage')
    return dict(rows=rows,segments=segments,credit=CFG['credit'])
def run(out,row,rev):
    k,*a=row['args'];d=report()if k=='summary'else sim(a[0])if k=='sim'else local(a[0],out)
    put(out/'data.json',d)
    return dict(status='measured',positions=0,physical=0,digest=sha(out/'data.json'))
