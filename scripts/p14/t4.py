"""Cross-foot spatial history audit using every W2 period parent on two thin layers."""
from .common import *
from . import w2,j2,w4,s,d4
import numpy as np,ctypes as ct
from collections import Counter,defaultdict

LABEL='P14T4'
PREFIX='P04-dev-PX14T4-'
D=W/LABEL
PLAN=ROOT/'experiments/terrain_memory/p14/t4-protocol.json'
REG=PLAN.with_name('t4.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
END=PREFIX+'summary'
IDS=w2.IDS
LIB=ROOT/'work/memoryT4/w2_trot.so'
UP=d4.path('W2')


def job(i):return PREFIX+f'control-{i}'


def build():
    rows={}
    for i in IDS:add(rows,job(i),'control',['pair',i],8,ram=2,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(protocol=sha(PLAN),lib=sha(LIB),M=sha(w4.m_speed.library),veto=j2.binding()['veto'])
def verify(t):check(t==dict(t,**binding()),'T4 version')
def await_inputs(t):
    old=read(UP/w2.LABEL/'boundary.json')
    check(old['source']==CFG['W2']and old['M']==t['M']and old['veto']==t['veto'],'W2 signatures')
    check(len(IDS)==64 and j2.signed(UP,CFG['W2'],w2.END)['entries']==64,'panel')
def priority(r):return r['args']
def admit(r,active,tasks,rows):
    # Do not crowd the primary motion studies with the secondary memory test.
    return len(active)<min(3,int(os.getenv('P14_CPU_WORKERS','3')))


def describe(events,e):
    log=[]
    for v in events:
        foot,prior=int(v[1]),int(v[3])
        elapsed=round(float(v[0])*.0002,7)
        r=dict(at=elapsed,sub=int(v[0]),foot=foot,cell=int(v[2]),last_foot=prior,
               incoming_mm=float(1000*v[4]),retained_mm=float(1000*v[5]),busy=bool(v[6]),
               idle_s=float(v[7]),since_deposit_s=float(v[8]),approach_distance=float(v[9]),
               previous_sources=int(v[21]),loaded=bool(v[14]>=0),
               first_sub=int(v[14]),max_N=float(v[18]),impulse_Ns=float(v[20]))
        r.update(inherited=bool(v[4]>0 and not v[6] and prior>=0),
                 changed=bool(v[4]!=v[5]),cross=prior>=0 and prior!=foot,
                 front_to_rear=prior in (0,1) and foot in (2,3))
        if r['inherited'] and r['loaded']:
            r['separation_at_load']=float(v[17])
            r['same_disk']=bool(v[17]<.044)
            # Conditional audit at the known deposition and contact times. These times
            # are selected by the simulation and are not available to a deployed map.
            k=int(np.clip(round((elapsed-v[8])/.002)-1,0,len(e)-1))
            j=int(np.clip(int(v[14])//10,0,len(e)-1))
            def xy(t,f):return e[t,8:10]+e[t,100+3*f:102+3*f]
            r['estimated_separation']=float(np.linalg.norm(xy(k,prior)-xy(j,foot)))
            r['time_since_prior_s']=float(.0002*v[14]-elapsed+v[8])
        log.append(r)
    return log


def trial(env,i,start,material,mode):
    ctl=ct.CDLL(str(LIB)).t4_set
    ctl.argtypes=[ct.c_void_p,ct.c_int];ctl.restype=None
    log=np.zeros((512,24))
    ctl(log.ctypes.data,mode)
    d=w2.spec(i)
    try:
        args=w2.params('period',d['speed'],env,w2.T)
        a,z,e,r,w=w2.invoke(args,d,start,w2.MATERIAL[material],w2.commands(d))
        q=d4.read_diagnostic(LIB)
    finally:ctl(None,0)
    check(not log[0,1]and np.isfinite(log).all()and q[4]==0,'log or domain')
    lifts=w2.measure(a,z,e,r,w)
    w4.observe(a,z,e)
    events=describe(log[1:1+int(log[0,0])],e)
    keep=[v for v in events if v['inherited'] and v['loaded']]
    changed=[v for v in events if v['changed']]
    a.update(profile=material,mode=mode,variant=CFG['modes'][mode],key=material+'_'+str(mode),
        layout=d['layout'],mission=d['mission'],bookings=len(events),loaded_visits=sum(v['loaded'] for v in events),
        inherited=sum(v['inherited'] for v in events),inherited_loaded=len(keep),other_leg=sum(v['cross'] for v in keep),
        front_back=sum(v['front_to_rear'] for v in keep),disjoint=sum(not v['same_disk'] for v in keep),
        overlapping=sum(v['same_disk'] for v in keep),modified=len(changed),
        intervention=changed[0]['sub'] if changed else None)
    return a,events,z,e,r,w,lifts


def triggers(events,mode):
    for q in events:
        if not q['inherited']:continue
        if mode==1 and q['cross']:return True
        if mode==2 and q['approach_distance']>=.044:return True
        if mode==3 and q['idle_s']>0:return True
    return False


def panel(out,i,fields=None):
    start=d4.initial('W2',w2,i)
    k=w2.job(i,1);earlier=d4.signed('W2',k)
    env=w2.sim.environment(LIB)
    table=[];steps=[];count=0
    for name in fields or CFG['profiles']:
        old=next(a for a in earlier['rows']if a['variant']=='period'and a['profile']==name)
        f=UP/k/(old['key']+'.npz');check(sha(f)==old['trajectory_sha256'],'stored case')
        for mode in range(4):
            put(out/'live.json',dict(at=now(),phase=[name,mode],completed=len(table),planned=8))
            if mode and not triggers(refs,mode):
                row=dict(original,key=name+'_'+str(mode),variant=CFG['modes'][mode],mode=mode,
                         reused='no changed input',first_changed_command=None)
                events=refs
            else:
                row,events,z,e,r,w,lifts=trial(env,i,start,name,mode)
                count+=1
                row.update(source_job=k,source_key=old['key'],reused=None)
                if mode==0:
                    check(all(row[x]==old[x]for x in ['ctrl_hash','qualified','steps','progress_m','slip_m','stop']),'identity')
                    with np.load(f) as before:
                        check(np.array_equal(z[::5,:37],before['state'])and np.array_equal(z[:,37:49],before['command']),'state identity')
                    baseline=z[:,:49].copy();refs=events
                n=min(len(z),len(baseline))
                bound=min(n,row['intervention']//10) if row['intervention'] is not None else n
                check(np.array_equal(z[:bound,:49],baseline[:bound]),'early state or control difference')
                index=np.flatnonzero(np.any(z[:n,37:49]!=baseline[:n,37:49],axis=1))
                row['first_changed_command']=int(index[0]) if len(index)else None
                if row['ctrl_hash']==old['ctrl_hash'] and np.array_equal(z[:,:49],baseline):
                    row['source_trajectory']=old['trajectory_sha256']
                else:
                    check(mode and row['modified']>0,'spurious difference')
                    row['trajectory_sha256']=w2.store_trace(out/(row['key']+'.npz'),z,e,r,w,lifts)
            if not mode:original=row
            steps.extend([dict(event,profile=name,mode=mode)for event in events])
            table.append(row)
    return dict(parent=i,physical=count,rows=table,events=steps)


def report():
    stats=defaultdict(Counter);actual=0
    for i in IDS:
        t=s.get(job(i))
        check(len(t['rows'])==8,'coverage')
        actual+=t['physical']
        for r in t['rows']:
            g=stats[r['key']]
            g.update(tests=1,passed=r['qualified'],completed=r['completed'],altered=r['modified']>0,
              cross=r['other_leg'],loaded=r['inherited_loaded'],front_back=r['front_back'],
              disjoint=r['disjoint'],overlap=r['overlapping'],invalid=not r['numerical_ok'],
              changed_commands=r['first_changed_command']is not None,reused=bool(r['reused']))
    return dict(total_physical=actual,assigned=512,groups=stats,formal=False)


def run(out,row,rev):
    mode,*args=row['args']
    if mode=='pair':obj=panel(out,*args);n=obj['physical']
    else:obj=report();n=0
    put(out/'data.json',obj)
    return dict(status='measured',positions=row['positions'],physical=n,digest=sha(out/'data.json'))
