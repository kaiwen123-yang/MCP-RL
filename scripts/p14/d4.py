"""Replay each stored failed physical command path with a non-intervening geometry logger."""
from .common import *
from . import j2,w2,w3,w3_data,w4
import csv, ctypes as ct, functools, numpy as np, hashlib
from collections import Counter, defaultdict

LABEL='P14D4'
PREFIX='P04-dev-PX14D4-'
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/d4-protocol.json'
REG=PLAN.with_name('d4.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
END=PREFIX+'summary'
LIB=ROOT/'work/collisionD4/w2_trot.so'
WIDE=ROOT/'work/extentD4/w2_trot.so'
FILES=[ROOT/'results/terrain_memory/p14/contact-20261226'/(n+'.csv') for n in CFG['inputs']]


@functools.lru_cache(None)
def cases():
    groups=defaultdict(list)
    for file in FILES:
        with file.open() as f:
            for r in csv.DictReader(f):
                if not r['stop']:continue
                key=(file.name,r['job'],r['ctrl_hash'],r.get('slot',r.get('profile')))
                groups[key].append((r['key'],r['trajectory_sha256']))
    table=[(j,n,a)for (s,j,h,m),rows in sorted(groups.items()) for n,a in [(rows[0][0],rows)]]
    check(sum(len(a)for j,n,a in table)==CFG['total'],'known failures')
    return table


def groups():return [cases()[i:i+CFG['batch']]for i in range(0,len(cases()),CFG['batch'])]
def job(g):return PREFIX+f'control-{g:03d}'


def build():
    rows={}
    for g,c in enumerate(groups()):add(rows,job(g),'control',['audit',g],len(c),ram=2,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(plan_sha=sha(PLAN),library=sha(LIB),original=sha(w2.LIB),sources=[sha(f) for f in FILES])
def verify(t):check(t==dict(t,**binding()),'D4 hashes')
def path(lane):return BASE/('MCP-RL-p04-'+CFG[lane][:12])/'work/p04'
def await_inputs(t):
    check(read(path('W2')/'P14W2/boundary.json')['lib']==t['original'],'world source')
    check(len(cases())==532,'unique sequences')
    heads()
def priority(r):return r['args']
def admit(r,active,tasks,rows):
    peer=read(path('W4')/'P14W4/latest.json')
    return len(active)<int(os.getenv('P14_CPU_WORKERS','4')) and len(active)+len(peer['active'])<19


@functools.lru_cache(None)
def heads():
    out={}
    for m in w3.REGIMES:
        out[m]=[]
        for seed in w3.SEEDS:
            k=w3.network(m,seed)
            a=signed('W3',k);f=path('W3')/k/'model.npz'
            check(a['digest']==sha(f),'trained weights')
            out[m].append(w3.fit.parameters(f,3))
    return out


def signed(lane,k):return j2.signed(path(lane),CFG[lane],k)
def initial(lane,owner,i):
    k=owner.entry(i);f=path(lane)/k/'integration.npz'
    check(sha(f)==signed(lane,k)['state'],'entry')
    with np.load(f) as z:return z['q0'],z['state']


def read_diagnostic(lib):
    fn=ct.CDLL(str(lib)).d4_read;fn.argtypes=[ct.c_void_p];fn.restype=None
    out=np.zeros(32)
    fn(out.ctypes.data)
    return out


def replay(env,record):
    k,name,aliases=record
    lane,owner=('W2',w2)if k.startswith(w2.PREFIX)else ('W3',w3)
    bundle=signed(lane,k);i=bundle['parent']
    arm=next(r for r in bundle['rows']if r['key']==name)
    start=initial(lane,owner,i)
    if lane=='W2':
        d=w2.spec(i);m=w2.MATERIAL[arm['profile']]
        args=w2.params(arm['variant'],d['speed'],env,w2.T)
    else:
        d=w3_data.mission(i,arm['slot'])
        m=w3_data.task(i,arm['slot'])[arm['regime']]
        args=w3_data.options(arm['variant'],env,d,arm['clock'],heads())
    a,z,e,r,t=w2.invoke(args,d,start,m,w2.commands(d,args['n']))
    diag=read_diagnostic(LIB)
    check(a['stop'] in ('physical_fall/nonfoot','joint_range'),'termination missing')
    check(a['stop']=='joint_range' or bool(diag[9] or diag[10]),'unclassified terminal')
    check((diag[9] or diag[10]) == 0 if a['stop']=='joint_range' else bool(diag[9] or diag[10]),'disjoint stops')
    check(diag[11] not in (26,39,52,65),'foot alias')
    body=env[0].body(int(diag[12])).name if diag[10] else ''
    cause='body_threshold' if diag[9] else 'contact' if diag[10] else 'joint_range'
    for alias,digest in aliases:
        src=next(q for q in bundle['rows']if q['key']==alias)
        check(all(a[field]==src[field]for field in ['ticks','steps','stop','input_sha','ctrl_hash','slip_m','progress_m']),'exact command replay')
        f=path(lane)/k/(alias+'.npz')
        check(sha(f)==digest==src['trajectory_sha256'],'trace')
        with np.load(f)as q:
            check(np.array_equal(q['state'],z[::5,:37]) and np.array_equal(q['command'],z[:,37:49]),'source state')
    return dict(lane=lane,parent=i,job=k,key=name,aliases=aliases,ctrl_hash=a['ctrl_hash'],material=m['name'],
                study='collection' if lane=='W3' and i not in w3.TEST else 'test',time=a['steps']*.0002,
                stop=a['stop'],cause=cause,body=body,geometry=int(diag[11]),footprint_over_contact=bool(diag[16]),
                contacts=int(diag[10]),pose_limit=bool(diag[9]),z=diag[6],roll=diag[7],pitch=diag[8],
                depth=a['max_yield_m'],foot_bottom=diag[17:21].tolist(),sink=diag[21:25].tolist(),
                outside_grid=int(diag[1]),actual_clamped=int(diag[4]),speed=d['speed'],entry_hash=a['input_sha'])


def report():
    rows=[];observed=Counter()
    for g,group in enumerate(groups()):
        a=w4.s.get(job(g))['rows']
        check(len(a)==len(group),'batch')
        rows.extend(a)
    for r in rows:observed[r['lane']+'/'+r['cause']+'/'+r['body']]+=len(r['aliases'])
    check(sum(observed.values())==CFG['total'],'complete')
    return dict(counts=observed,replays=len(rows),source_failures=CFG['total'],formal=False)


def run(out,row,rev):
    mode,*args=row['args'];n=0
    if mode=='audit':
        env=w2.sim.environment(LIB)
        batch=groups()[args[0]];records=[]
        for record in batch:
            put(out/'live.json',dict(at=now(),phase=record[1],completed=len(records),planned=len(batch)))
            records.append(replay(env,record))
        obj=dict(rows=records);n=len(records)
    else:obj=report()
    put(out/'data.json',obj)
    return dict(positions=row['positions'],physical=n,status='measured',digest=sha(out/'data.json'))
