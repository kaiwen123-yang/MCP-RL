"""Force-readout sensitivity. Both arms preserve the original actuator boundaries."""
from .common import *
from . import e5,w2,j2,s
import numpy as np,itertools
from collections import Counter,defaultdict

LABEL='P14E6'
PREFIX='P04-dev-PX14E6-'
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/e6-protocol.json'
REG=PLAN.with_name('e6.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
IDS=list(e5.IDS)
UP=BASE/('MCP-RL-p04-'+CFG['E5'][:12])/'work/p04'
LIB=ROOT/'work/estimateE6/w2_trot.so'
END=PREFIX+'summary'


def job(i):return PREFIX+f'control-{i}'


def build():
    rows={}
    for i in IDS:add(rows,job(i),'control',['test',i],24,ram=2.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(plan_hash=sha(PLAN),E5=sha(e5.REG),M=sha(e5.w4.m_speed.library),
                veto=j2.binding()['veto'],lib=sha(LIB),source_models=e5.prior()[-1])


def verify(t):check(t==dict(t,**binding()),'E6 model seal')
def await_inputs(t):
    a=read(UP/e5.LABEL/'boundary.json')
    check(t['E5']==a['registry'] and CFG['E5']==a['source'] and CFG['E4']==a['upstream'] and
          t['veto']==a['veto'] and t['M']==a['M'],'prior')
    check(e5.CFG['conditions']==['hard','smooth','weakening','carry','both','pliant'],'all conditions')
def priority(r):return r['args']
def admit(r,active,tasks,rows):
    if r['kind']=='summary':return True
    return len(active)<int(os.getenv('P14_CPU_WORKERS','2'))and (UP/e5.LABEL/'accepted'/(e5.job(r['args'][1])+'.json')).exists()


def original(k):return j2.signed(UP,CFG['E5'],k)


def panel(out,i):
    weights=e5.prior();check(original(e5.PACK)==weights[-1],'identical weights')
    a=original(e5.entry(i))
    if not a['entered']:return dict(parent=i,entered=False,physical=0,rows=[])
    f=UP/e5.entry(i)/'integration.npz'
    check(sha(f)==a['state'],'state')
    with np.load(f)as z:start=z['q0'],z['state']
    prior=original(e5.job(i))
    d=e5.design(i)
    check(prior['assignment']==d,'panel key')
    env=w2.sim.environment(LIB)
    ref=w2.commands(d,e5.CFG['steps'])
    rows=[]
    for q in prior['rows']:
        v=q['variant']
        if v not in ('force','joint'):continue
        f=UP/e5.job(i)/(q['saved_as']+'.npz')
        check(sha(f)==q['trajectory_sha256'],'old commands')
        put(out/'live.json',dict(at=now(),phase=q['key'],completed=len(rows),planned=24))
        a,z,e,r,wet,lifts,t=e5.test_one(env,d,start,e5.w4.SURFACES[q['profile']],ref,q['clock'],v,weights,LIB)
        check(a['key']==q['key'] and a['input_sha']==q['input_sha'],'paired state and task')
        check(np.array_equal(t[:,14:18],np.maximum(0.,e[:,4:8]+20.*t[:,:4])),'unclipped estimate')
        with np.load(f)as old:before=old['command']
        n=min(len(z),len(before));different=np.flatnonzero(np.any(before[:n]!=z[:n,37:49],axis=1))
        first=np.flatnonzero((abs(t[:,:4])*20.>30.).any(1))
        change=int(different[0]) if len(different)else None
        if change is not None:check(len(first)>0 and change>=first[0]+a['hold'],'command causality')
        a.update(first_change=change,first_clipped=int(first[0]) if len(first)else None,before=q['trajectory_sha256'],
                 release_origin=e5.job(i),source_arm=q['key'],unchanged=a['ctrl_hash']==q['ctrl_hash'])
        if not a['unchanged']:
            file=out/(a['key']+'-estimate.npz')
            np.savez_compressed(file,prediction=t[:,:22].astype('f4'))
            a.update(estimate_sha256=sha(file),trajectory_sha256=w2.store_trace(out/(a['key']+'.npz'),z,e,r,wet,lifts))
        rows.append(a)
    check(len(rows)==24,'count')
    return dict(parent=i,assignment=d,rows=rows,physical=len(rows),entered=True)


def report():
    counts=defaultdict(Counter);missing=[]
    for i in IDS:
        q=s.get(job(i))
        if not q['entered']:missing.append(i);continue
        ref={r['key']:r for r in original(e5.job(i))['rows']}
        for a in q['rows']:
            base=ref[a['key']]
            counts[a['variant']+'_'+a['clock']].update(n=1,old=base['qualified'],updated=a['qualified'],
              gains=a['qualified']and not base['qualified'],losses=base['qualified']and not a['qualified'],
              same=a['unchanged'],invalid=not a['numerical_ok'],bad=a['unverified_lifts'])
    return dict(groups=counts,missing=missing,formal=False)


def run(out,row,rev):
    k,*args=row['args']
    if k=='test':obj=panel(out,*args);n=obj['physical']
    else:obj=report();n=0
    put(out/'data.json',obj)
    return dict(status='measured' if obj.get('entered',True)else'no_entry',physical=n,
                positions=row['positions'],digest=sha(out/'data.json'))
