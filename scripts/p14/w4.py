"""Paired timing and FIFO grid with a blind speed rule tested on unused 60 s starts."""
from .common import *
from . import w2, w3, w3_data, g3, j2, s, m_speed
import numpy as np
import itertools
from collections import Counter, defaultdict

LABEL = 'P14W4'
PREFIX = 'P04-dev-PX14W4-'
D = W/LABEL
GPU = False
PLAN = ROOT/'experiments/terrain_memory/p14/w4-protocol.json'
REG = PLAN.with_name('w4.json')
CFG = read(PLAN)
SCOPE = CFG['scope']
BLOCKS = {k:range(*v) for k,v in CFG['ranges'].items()}
IDS = [i for block in BLOCKS.values() for i in block]
SHORT = IDS[:-len(BLOCKS['long'])]
GATE = PREFIX+'rule'
END = PREFIX+'summary'
SURFACES = {v['name']:v for j in range(12) for v in w3_data.task(w3.TEST.start,j).values()}
CLOCKS = CFG['clocks']


def entry(i): return PREFIX+'entry-'+str(i)
def job(i,g): return PREFIX+f'control-{i}-{g}'


def build():
    rows={}
    for i in IDS:
        add(rows,entry(i),'entry',['entry',i],1,ram=2.5,disk=1)
    for i in SHORT:
        for g in range(3):
            add(rows,job(i,g),'control',['matrix',i,g],36,[entry(i)],ram=2,disk=1)
    add(rows,GATE,'report',['rule'],0,[job(i,g) for i in BLOCKS['grid'] for g in range(3)],ram=2,disk=1)
    for i in BLOCKS['long']:
        add(rows,job(i,3),'control',['long',i],12,[entry(i),GATE],ram=2.8,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=3,disk=1)
    return rows


def load(write=False): return registry(sys.modules[__name__],write)


def binding():
    return dict(protocol=sha(PLAN), lib=sha(w2.LIB), M=sha(m_speed.library), veto=j2.binding()['veto'],
                w2=sha(w2.PLAN), w3=sha(w3.PLAN), surfaces=SURFACES)


def verify(t): check(t==dict(t,**binding()),'W4 artifact')


def await_inputs(t):
    check(len(IDS)==len(set(IDS))==128 and not set(IDS).intersection([*w2.IDS,*w3.IDS,*j2.IDS,*w2.j3.IDS]),'input independence')
    for lane,prior in [('W2',w2),('W3',w3)]:
        rev=CFG[lane]
        root=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'
        check(j2.signed(root,rev,prior.END)['formal'] is False,'previous signed results')
        b=read(root/prior.LABEL/'boundary.json')
        check(b.get('lib',b.get('source_geometry'))==t['lib'] and b['veto']==t['veto'],'same plant and archived veto')
    check(set(CFG['surfaces'])<=set(SURFACES),'registered materials')
    j2.params()


def priority(r):
    a,*v=r['args']
    return (dict(rule=0,matrix=1,long=2,entry=3,summary=4)[a],v)


def assignment(i):
    block=next(k for k,v in BLOCKS.items() if i in v)
    pos=i-BLOCKS[block].start
    rng=np.random.default_rng(CFG['seed']+i)
    if block=='grid':
        speed_idx,route=divmod(int(np.random.default_rng(CFG['seed']+pos//16).permutation(16)[pos%16]),4)
        speed=CFG['speeds'][speed_idx]
        layout=(speed_idx+route+pos//16)%4
    elif block=='long':
        speed=CFG['speeds'][pos%4]
        route=3
        layout=2
    else:
        speed=.9 if block=='fast' else 1.2
        route,layout=divmod(int(np.random.default_rng(BLOCKS[block].start+CFG['seed']).permutation(16)[pos]),4)
    return dict(parent=i,cohort=block,route=route,speed=speed,layout=w2.CFG['layouts'][layout],
                frac=.10 if block=='long' else float(rng.uniform(.20,.78)),
                bend=(1 if (pos//4+pos//16)%2 else -1),mission='repeat' if block=='long' else w2.CFG['tasks'][route])


def options(d, env, tag, clock, n):
    a=w2.params('both',d['speed'],env,n)
    controller=list(w2.sim.config(a['controller']))
    controller[:2]=CFG['gaits'][tag]
    a['controller']=controller
    a['hold']=int(clock!='clean')
    if clock=='band_fifo': a['obs'][5]=5
    return a


def score(r):
    if not r['qualified']: return 1.
    dist=r['target_m']
    return (.45*min(1.,r['rmse']/(.1*r['speed']))+.30*min(1.,r['slip_m']/(.1*dist))
            +.15*min(1.,r['projection_fraction']/.15)+.10*min(1.,r['work_J']/(300.*dist)))


def select(rows):
    rule={}; totals={}
    for v in CFG['speeds']:
        k=str(v)
        values={}
        for tag in CFG['gaits']:
            t=[r for r in rows if r['speed']==v and r['variant']==tag and r['clock']!='band_fifo' and r['cohort']=='grid']
            check(len({(r['parent'],r['profile'],r['clock']) for r in t})==len(t),'paired grid')
            values[tag]=[sum(r['qualified'] for r in t),sum(score(r) for r in t)/len(t) if t else 1.,len(t)]
        check(len({e[2] for e in values.values()})==1,'equal extent')
        rule[k]=min(values,key=lambda g:(-values[g][0],values[g][1]))
        totals[k]=values
    return dict(selected=rule,totals=totals,criterion=CFG['selection'])


def conditions(i,g,rule=None):
    if g==3:
        tag=rule[str(assignment(i)['speed'])]
        for name in CFG['long_surfaces']:
            for k in CFG['long_gaits']:
                yield name,'clean',k,tag if k=='selected' else k
    else:
        for name in CFG['surfaces'][3*g:3*g+3]:
            for clock in CLOCKS:
                for tag in (['short','period'] if clock=='band_fifo' else CFG['gaits']):
                    yield name,clock,tag,tag


def observe(a,z,e):
    t=g3.timing(z[:,73:88],e[:,12:16],e[:,240:256])
    a.update({k:v for k,v in t.items() if not isinstance(v,list)})
    check(a['unverified_lifts']==a['released_unloaded'],'release audit')
    air=z[:,76:80]>0
    loaded=e[:,12:16]>=15.
    a.update(planned_duty=float((~air).mean()),loaded_duty=float(loaded.mean()),
             mismatch=float((loaded==air).mean()),below_pair=float((loaded.sum(1)<2).mean()),
             first_limit_time_s=float(.002*np.argmax(z[:,73]>0)) if a['sat_ticks'] else None,
             slip_m_m=float(a['slip_m']/a['target_m']),work_J_m=float(a['work_J']/a['target_m']),
             knee_high=float(np.max(z[:,9:19:3])),timing_loss=score(a))
    return a


def run_matrix(out,i,g,initial,rule=None):
    records=[]; d=assignment(i); seen={}
    if initial is None: return dict(parent=i,entered=False,physical=0,rows=[])
    n=CFG['long_ticks'] if g==3 else CFG['ticks']
    ref=m_speed.commands(d['speed'],3,d['bend'],n) if g==3 else w2.commands(d,n)
    env=w2.sim.environment(w2.LIB)
    todo=list(conditions(i,g,rule))
    for name,clock,arm,tag in todo:
        key=f'{name}_{clock}_{arm}'
        sig=(name,clock,tag)
        if sig in seen:
            src=seen[sig]
            records.append(dict(src,key=key,variant=arm,reused=src['key']))
            continue
        put(out/'live.json',dict(at=now(),phase=key,completed=len(records),planned=len(todo)))
        args=options(d,env,tag,clock,n)
        a,z,e,r,wet=w2.invoke(args,d,initial,SURFACES[name],ref)
        lifts=w2.measure(a,z,e,r,wet)
        observe(a,z,e)
        a.update(key=key,profile=name,variant=arm,clock=clock,actual_gait=tag,reused=None,
                 cohort=d['cohort'],mission=d['mission'],layout=d['layout'],bend=d['bend'],
                 trajectory_sha256=w2.store_trace(out/(key+'.npz'),z,e,r,wet,lifts))
        records.append(a);seen[sig]=a
    check(len({a['input_sha'] for a in records})==1,'different initial states')
    return dict(parent=i,assigned=d,entered=True,physical=len(seen),rows=records)


def source(i):
    a=s.get(entry(i))
    if not a['entered']:return None
    f=W/entry(i)/'integration.npz'
    check(sha(f)==a['state'],'source changed')
    with np.load(f)as z:return z['q0'],z['state']


def grid():
    return [r for i in BLOCKS['grid'] for g in range(3) for r in s.get(job(i,g))['rows']]


def report():
    rule=s.get(GATE)
    check(rule==select(grid()),'blind timing rule')
    missing=[]; states=set(); counts=defaultdict(Counter)
    physical=0
    for i in IDS:
        a=s.get(entry(i))
        if not a['entered']:missing.append(i);continue
        check(a['state'] not in states,'duplicate start');states.add(a['state'])
        for g in ([3] if i in BLOCKS['long'] else range(3)):
            b=s.get(job(i,g))
            physical+=b['physical']
            check(len(b['rows'])==(12 if g==3 else 36) and b['assigned']==assignment(i),'coverage')
            for r in b['rows']:
                c=counts['/'.join(r[k]for k in ('cohort','variant','clock'))]
                c.update(n=1,pass_count=r['qualified'],reused=bool(r['reused']),bad=r['unverified_lifts'],
                         completed=r['completed'],invalid=not r['numerical_ok'],late=r['late'])
    return dict(rule=rule,groups=counts,missing=missing,physical_routes=physical,entries=len(states),formal=False)


def run(out,row,rev):
    mode,*args=row['args'];n=0
    if mode=='entry':
        from .m_run import fresh
        i=args[0]; a=fresh(out,i);n=1
        obj=dict(parent=i,entered=a is not None,state=sha(out/'integration.npz') if a else None)
    elif mode=='rule':obj=select(grid())
    elif mode in ('long','matrix'):
        i=args[0]
        obj=run_matrix(out,i,3 if mode=='long' else args[1],source(i),s.get(GATE)['selected'] if mode=='long' else None)
        n=obj['physical']
    else:obj=report()
    put(out/'data.json',obj)
    return dict(status='measured' if obj.get('entered',True) else 'no_entry',
                positions=row['positions'],physical=n,digest=sha(out/'data.json'))
