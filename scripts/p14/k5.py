"""External instrument replay. Nine public recordings, no plant rollouts or policy updates."""
from .common import *
from . import k5_replay as sensor,g2,go2_cdr as go,s,motion_stats as stats
from collections import Counter,defaultdict
import functools,numpy as np

PLAN=ROOT/'experiments/terrain_memory/p14/k5-protocol.json'
REG=PLAN.with_name('k5.json')
CFG=read(PLAN)
LABEL='P14K5';PREFIX='P04-dev-PX14K5-'
GPU=False;D=W/LABEL
SCOPE=CFG['scope'];END=PREFIX+'summary'
IDS=list(range(1,10))


def job(i):return PREFIX+'reference-'+str(i)


def build():
    rows={}
    for i in IDS:add(rows,job(i),'report',['external',i],0,ram=4,disk=3)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)


@functools.lru_cache(1)
def fingerprint(device,inode,size,mtime):return sha(g2.RAW)
def binding():
    u=g2.RAW.stat()
    return dict(protocol=sha(PLAN),lib=sha(sensor.LIB),M=sha(motion_library()),G2=sha(g2.REG),
                raw=fingerprint(u.st_dev,u.st_ino,u.st_size,u.st_mtime_ns),archive_bytes=u.st_size)
def motion_library():return sensor.m_speed.library
def verify(t):check(t==dict(t,**binding()),'K5 identity')
def await_inputs(t):
    check(t['raw']==CFG['archive_sha256']==g2.CFG['sha256']and t['archive_bytes']==g2.CFG['bytes'],'Go2 source')
    check(sensor.MODES==CFG['modes']and len(IDS)==len(g2.CFG['trajectories']),'cases')
    for name in ('G2','H4','U5'):
        folder=BASE/('MCP-RL-p04-'+CFG[name][:12])/'work/p04'/('P14'+name)
        v=read(folder/'boundary.json');check(v['source']==CFG[name],'comparison')
        if name=='G2':check(v['registry']==t['G2'],'metadata')
        else:check(v['M']==t['M'],'nominal model')

def priority(r):return r['args']
def admit(row,active,tasks,rows):return len(active)<int(os.getenv('P14_CPU_WORKERS','2'))


def evaluate(out,i):
    file=out/'windows.npz'
    def handle(bag):
        meta,items=sensor.analyze(bag,CFG)
        np.savez_compressed(file,**items)
        return meta
    put(out/'live.json',dict(at=now(),phase='public recording',record=i))
    data=go.read_trial(g2.RAW,i,out,handler=handle)
    check(len(data['metrics'])==196 and len(data['sensors'])==42 and len(data['timing'])==4,'complete battery')
    gait,ground,route,distance=g2.CFG['trajectories'][i-1]
    return dict(trial=i,role='engineering'if i==1 else 'other_recording',windows=sha(file),
                gait=gait,terrain=ground,route=route,listed_distance=distance,**data)


def combine(records):
    check([a['trial']for a in records]==IDS,'record count')
    grouped=defaultdict(dict);available=defaultdict(list)
    for a in records[1:]:
        for v in a['metrics']:
            if v['case']!='as_recorded'or v['phase_ns']!=0:continue
            key=v['ticks'],v['method']
            check(a['trial']not in grouped[key],'duplicate')
            grouped[key][a['trial']]=v
        for row in a['sensors']:
            if row['case']=='as_recorded'and row['phase_ns']==0:available[row['method']].append(row)
    scores=[];contrasts=[]
    for (ticks,method),g in grouped.items():
        check(set(g)==set(IDS[1:]),'evaluation recordings')
        profile=dict(ticks=ticks,method=method,trials=len(g),windows=sum(v['valid']for v in g.values()))
        for key in ['rmse','mae','vertical_rmse','heading_vector_rmse','bias']:
            data=[a[key]for a in g.values()];profile[key]=float(np.mean(data))
            profile[key+'_median']=float(np.median(data))
            profile[key+'_worst_abs']=float(np.max(np.abs(data)))
        scores.append(profile)
    for ticks in CFG['windows_ticks']:
        tests=[('force_only','right'),('force_only','balance'),('velocity_only','right'),
               ('velocity_only','balance'),('highpass','right'),('highpass','balance'),('robust','right'),
               ('balance','right'),('right','center_pressure'),('right','center_knee'),('right','center_gait')]
        for a,b in tests+[('interaction','additive')]:
            for metric in ['rmse','mae','vertical_rmse','heading_vector_rmse']:
                recipe={a:1.,b:-1.} if a!='interaction'else dict(balance=1.,velocity_only=-1.,force_only=-1.,right=1.)
                dd={i:[sum(sign*grouped[ticks,name][i][metric]for name,sign in recipe.items())]for i in IDS[1:]}
                item=stats.paired_values(dd,len(dd),metric,a,b,str(ticks),'records L2-L9')
                contrasts.append(item)
    state=[]
    for k,info in available.items():
        state.append(dict(method=k,n=len(info),ever_over_1mps_z=sum(q['first_abs_vz_above_1_s']is not None for q in info),
           active=float(np.mean([q['kinematic_active']for q in info])),
           acceleration_bias=float(np.mean([q['accel_z_mean']for q in info])),
           max_direct_delta=float(max(q['max_integrated_delta']for q in info))))
    return dict(methods=scores,contrasts=contrasts,observer=state,formal=False,hardware_run=False,
        credit=CFG['credit'],source=CFG['source'],engineering=1,outer=IDS[1:],upper_bound=float(sensor.HIGH))


def run(out,row,rev):
    kind,*args=row['args']
    obj=evaluate(out,*args)if kind=='external'else combine([s.get(job(i))for i in IDS])
    put(out/'data.json',obj)
    return dict(status='measured',physical=0,positions=0,digest=sha(out/'data.json'))
