"""D5. Paired lower-leg collision checks on whole prespecified panels."""
from .common import *
from . import w2,w3,w3_data,d4,w4,s
import numpy as np,ctypes as ct
from collections import Counter,defaultdict

LABEL='P14D5'
PREFIX='P04-dev-PX14D5-'
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/d5-protocol.json'
REG=PLAN.with_name('d5.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
LIB=ROOT/'work/footprintD5/w2_trot.so'
END=PREFIX+'summary'
GPU=False
PARENTS=list(w2.IDS)+list(w3.TEST)
PROFILES=['slow_mw','deep','pliant']


def tasks(i):
    if i in w2.IDS:return [('W2',w2.job(i,1),'slow_mw_period')]
    return [('W3',w3.job(i),f'{j:02}_delivery_archive')for j in (8,11)]


def modes(i):return [0,1,2] if PARENTS.index(i)%4==0 else [1,2]
def job(i):return PREFIX+f'control-{i}'


def build():
    rows={}
    for i in PARENTS:add(rows,job(i),'control',['pair',i],len(tasks(i))*len(modes(i)),ram=2,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(protocol=sha(PLAN),lib=sha(LIB),veto=w2.j2.binding()['veto'],M=sha(w4.m_speed.library))
def verify(t):check(t==dict(t,**binding()),'D5 version')
def await_inputs(t):
    for lane,owner in [('W2',w2),('W3',w3)]:
        a=d4.signed(lane,owner.END)
        check(a['formal']==False and CFG[lane]==d4.CFG[lane],'prior scopes')
    m,_=w2.sim.environment(LIB)
    check(all(m.body(int(m.body_parentid[m.geom_bodyid[g]])).name.endswith('_calf')for g in [26,39,52,65]),'leg hierarchy')
def priority(r):return (0 if r['kind']=='control' else 1,r['args'])
def admit(r,active,tasks,rows):
    # Background contact sensitivity. The principal studies have priority.
    return len(active)<int(os.getenv('P14_CPU_WORKERS','3'))


def execute(i,task,mode,env,start):
    lane,k,key=task
    bundle=d4.signed(lane,k)
    old=next(r for r in bundle['rows']if r['key']==key)
    f=d4.path(lane)/k/(key+'.npz')
    check(sha(f)==old['trajectory_sha256'],'original')
    if lane=='W2':
        d=w2.spec(i);mat=w2.MATERIAL[old['profile']]
        args=w2.params(old['variant'],d['speed'],env,w2.T)
    else:
        d=w3_data.mission(i,old['slot']);mat=w3_data.task(i,old['slot'])['delivery']
        args=w3_data.options('archive',env,d,old['clock'],{})
    call=ct.CDLL(str(LIB)).set_relief
    call.argtypes=[ct.c_int];call.restype=None;call(mode)
    try:
        a,z,e,r,wet=w2.invoke(args,d,start,mat,w2.commands(d,args['n']))
        diag=d4.read_diagnostic(LIB)
    finally:call(0)
    lifts=w2.measure(a,z,e,r,wet)
    same=all(a[field]==old[field]for field in ['ticks','steps','ctrl_hash','stop','progress_m','slip_m','qualified'])
    exact=a['input_sha']==old['input_sha']
    first=int(diag[26])if diag[25] else -1
    k0=min(first//10 if first>=0 else old['ticks'],len(z),old['ticks'])
    with np.load(f)as before:
        index=(k0+4)//5
        prefix=(np.array_equal(before['command'][:k0],z[:k0,37:49]) and
                np.array_equal(before['state'][:index],z[0:k0:5,:37]))
        same=same and np.array_equal(z[::5,:37],before['state'])
    check(exact and prefix,'diverged before contact')
    check((not mode and first<0 and same)or(mode and (first>=0 or same)),'unexplained change')
    a.update(parent=i,source_lane=lane,source_job=k,source_key=key,mode=mode,profile=mat['name'],
        source_hash=old['trajectory_sha256'],matched_prefix=k0,unchanged=bool(same),
        first_modified_query=first,modified_queries=int(diag[25]),contacts_suppressed=int(diag[31]),
        first_relief=float(diag[27]),initial_dist=float(diag[28]),max_relief=float(diag[30]),
        terminal_body=env[0].body(int(diag[12])).name if diag[10] else '',
        true_pose_limit=bool(diag[9]),end_z=float(diag[6])if a['stop'] else float(z[-1,2]),
        prior_stop=old['stop'],prior_qualified=old['qualified'],prior_completed=old['completed'],
        prior_slip=old['slip_m'],prior_ticks=old['ticks'],prior_progress=old['progress_m'])
    return a,z,e,r,wet,lifts


def cases(out,i):
    env=w2.sim.environment(LIB)
    start=d4.initial('W2',w2,i) if i in w2.IDS else d4.initial('W3',w3,i)
    rows=[]
    for task in tasks(i):
        for mode in modes(i):
            name=task[2]+'_'+str(mode)
            put(out/'live.json',dict(at=now(),phase=name,completed=len(rows),planned=len(modes(i))*len(tasks(i))))
            a,z,e,r,wet,lifts=execute(i,task,mode,env,start)
            a['key']=name
            if not a['unchanged']:
                a['trajectory_sha256']=w2.store_trace(out/(name+'.npz'),z,e,r,wet,lifts)
            rows.append(a)
    return dict(parent=i,rows=rows,physical=len(rows))


def report():
    groups=defaultdict(Counter);total=0
    for i in PARENTS:
        rows=s.get(job(i))['rows']
        check(len(rows)==len(tasks(i))*len(modes(i)),'denominators')
        for a in rows:
            q=groups[a['profile']+'_'+str(a['mode'])]
            q.update(n=1,old_count=a['prior_qualified'],old_complete=a['prior_completed'],
               complete=a['completed'],passed=a['qualified'],identical=a['unchanged'],changed=a['modified_queries']>0,
               extra=a['qualified']and not a['prior_qualified'],loss=a['prior_qualified']and not a['qualified'],
               pose=a['true_pose_limit'],joint=a['stop']=='joint_range',calf=a['terminal_body'].endswith('_calf'),
               invalid=not a['numerical_ok'])
            total+=1
    check(total==288,'panel')
    return dict(groups=groups,physical=total,policy_change=False,formal=False)


def run(out,row,rev):
    k,*args=row['args']
    if k=='pair':obj=cases(out,*args);n=obj['physical']
    else:obj=report();n=0
    put(out/'data.json',obj)
    return dict(status='measured',positions=row['positions'],physical=n,digest=sha(out/'data.json'))
