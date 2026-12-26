"""Gait reference, no fitting. Offline values never enter the controller."""
from .common import *
from . import j2,j3,go2_cdr,gait_metrics
from pathlib import Path
import numpy as np
LABEL='P14G2';D=W/LABEL;GPU=False
PREFIX='P04-dev-PX14G2-'
PLAN=ROOT/'experiments/terrain_memory/p14/g2-protocol.json'
REG=PLAN.with_name('g2.json');CFG=read(PLAN);SCOPE=CFG['scope']
END=PREFIX+'summary'
RAW=Path(os.getenv('P14_EXTERNAL',BASE/'P14-dev-20261226/work/study27/inputs'))/CFG['file']
OLD=BASE/('MCP-RL-p04-'+CFG['J3'][:12])/'work/p04'
def build():
    rows={}
    for k in range(1,10):add(rows,PREFIX+'reference-'+str(k),'report',['reference',k],0,ram=3,disk=2)
    for i in j3.IDS:add(rows,PREFIX+'read-'+str(i),'report',['simulated',i],0,ram=1,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1.5,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(protocol=sha(PLAN),raw=CFG['sha256'],length=RAW.stat().st_size,J3=CFG['J3'])
def verify(t):check(t==dict(t,**binding()),'gait seal')
def await_inputs(t):
    check(t['length']==CFG['bytes']and t['raw']==sha(RAW),'Go2 published data')
    check(j2.signed(OLD,t['J3'],j3.END)['entrances']==len(j3.IDS),'J3')
def priority(r):return r['args']
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    if r['args'][0]=='reference'and sum(z['args'][0]=='reference' for z in active)>=3:return False
    return len(active)<int(os.getenv('P14_CPU_WORKERS','12'))
def matched(i):
    key=j3.extra(i)
    fixed=j2.signed(OLD,CFG['J3'],key)
    tree=j2.signed(OLD,CFG['J3'],j3.job(i))
    rows=[]
    for t in fixed['arms']:
        if t['borrowed']:
            u,=[a for a in tree['rows']if a['key']==t['key']]
            check(u['trajectory_sha256']==t['trajectory_sha256'],'borrowed trajectory')
        f=OLD/(j3.job(i)if t['borrowed']else key)/(t['key']+'.npz')
        check(sha(f)==t['trajectory_sha256'],'same trace')
        row=dict(parent=i,key=t['key'],stage=t['stage'],variant=t['variant'],field=t['field'],route=t['route'],
            stop=t['stop'],strict=t['qualified'],progress=t['progress_m'],slip_m=t['slip_m'],vxy_rmse=t['vxy_rmse'],
            ticks=t['ticks'],speed_target=t['speed'],projection=t['projection_fraction'],window=False,source=sha(f))
        with np.load(f)as a:
            check(int(a['stride'])==5 and len(a['loads'])==t['ticks'],'100 Hz')
            if t['ticks']==3000:
                row.update(gait_metrics.sim_window(a['state'],a['loads'][::5],a['events'][::5],400),window=True)
        rows.append(row)
    return rows
def report():
    from . import s
    real=[];sim=[];bags=[]
    for key in build()[END]['needs']:
        a=s.get(key)
        if 'windows'in a:
            for row in a.pop('windows'):real.append(dict(trial=a['trial'],gait=a['gait'],terrain=a['terrain'],route=a['route'],**row))
            bags.append(a)
        else:sim.extend(a['sim'])
    check(len(sim)==960 and len(bags)==9 and len(real)>0,'gait audit')
    return dict(real=real,sim=sim,bags=bags,credit=CFG['credit'])
def run(out,row,rev):
    a,*arg=row['args']
    if a=='reference':
        k=arg[0];gait,terrain,route,distance=CFG['trajectories'][k-1]
        q=go2_cdr.read_trial(RAW,k,out)
        d=dict(trial=k,gait=gait,terrain=terrain,route=route,listed_distance=distance,**q)
    elif a=='simulated':d=dict(sim=matched(arg[0]))
    else:d=report()
    put(out/'data.json',d)
    return dict(status='measured',physical=0,positions=0,digest=sha(out/'data.json'))
