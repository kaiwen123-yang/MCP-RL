"""Hidden-grid sensitivity on the existing T4 inputs. No new controller or data split."""
from .common import *
from . import t4,w2,w4,d4,j2,s
from p09.reward import scoped
import itertools,hashlib,math,ctypes as ct,numpy as np
from collections import Counter,defaultdict

PLAN=ROOT/'experiments/terrain_memory/p14/t5-protocol.json'
REG=PLAN.with_name('t5.json')
LABEL='P14T5';D=W/LABEL;PREFIX='P04-dev-PX14T5-';GPU=False
CFG=read(PLAN);SCOPE=CFG['scope'];IDS=t4.IDS;END=PREFIX+'summary'
LIB=ROOT/'work/rasterT5/w2_trot.so'
UP=BASE/('MCP-RL-p04-'+CFG['T4'][:12])/'work/p04'
SPECS=[(pitch,*shift)for pitch,shift in itertools.product(CFG['pitch_mm'],CFG['phases'])]
ORIGINAL=(120,0,0)


def job(i):return PREFIX+'control-'+str(i)
def test_origin(i):return IDS.index(i)%8==0


def build():
    r={}
    for i in IDS:add(r,job(i),'control',['phase',i],28+2*test_origin(i),ram=3,disk=1)
    add(r,END,'summary',['summary'],0,list(r),ram=2,disk=1)
    return r


def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(lib=sha(LIB),M=sha(w4.m_speed.library),veto=j2.binding()['veto'],plan=sha(PLAN),
                          T4=CFG['T4'],T4_registry=sha(t4.REG),W2=CFG['W2'])
def verify(t):check(t==dict(t,**binding()),'T5 source')


def await_inputs(t):
    q=read(UP/t4.LABEL/'boundary.json')
    check(q['source']==t['T4'] and q['registry']==t['T4_registry'] and t4.CFG['W2']==t['W2'],'source')
    check(q['M']==t['M'] and q['veto']==t['veto'],'same motion')
    check(len(IDS)==64 and len(set(SPECS))==8 and SPECS[0]==ORIGINAL and
         CFG['profiles']==t4.CFG['profiles'] and CFG['modes']==t4.CFG['modes'][:2],'panel')


def priority(r):return r['args']
def admit(row,active,tasks,rows):
    if row['kind']=='summary':return True
    key=t4.job(row['args'][1])
    if len(active)>=1:return False
    if (UP/t4.LABEL/'accepted'/(key+'.json')).is_file():return True
    return read(UP/t4.LABEL/'status.json')['tasks'][key]['stage']in ('error','blocked')


def signed(i):
    k=t4.job(i);a=read(UP/t4.LABEL/'accepted'/(k+'.json'))
    check(a['source']==CFG['T4']and a['result']==sha(UP/k/'result.json')and a['lease']==sha(POOL/(k+'.json')),'T4 receipt')
    return j2.signed(UP,CFG['T4'],k)


def disk(d,r=.022):
    check(r>0 and d>=0,'geometry')
    z=min(1.,d/(2*r))
    return (2./math.pi)*(math.acos(z)-z*math.sqrt(max(0.,1.-z*z)))


def random_grid(d,size):
    check(d>=0 and size>0,'grid')
    z=d/size
    if z>=math.sqrt(2.):return 0.
    if z<=1.:return 1.-4*z/math.pi+z*z/math.pi
    lo=math.acos(1./z);hi=math.pi/2.-lo
    def area(t):return t-z*math.sin(t)+z*math.cos(t)+.5*z*z*math.sin(t)**2
    return max(0.,2./math.pi*(area(hi)-area(lo)))


def geometry(q):
    x=[r for r in q if r['inherited']and r['loaded']and r['cross']]
    y=[r['separation_at_load']for r in x]
    check(all(t>=0 and math.isfinite(t) for t in y),'distance')
    return dict(n_cross=len(y),disk44=sum(r<.044 for r in y),disk22=sum(r<.022 for r in y),
        overlap22=sum(disk(d)for d in y),overlap11=sum(disk(d,.011)for d in y),
        random120=sum(random_grid(d,.12)for d in y),random60=sum(random_grid(d,.06)for d in y),
        approach_false_positive=sum(r['approach_distance']<.044<=r['separation_at_load']for r in x),
        approach_false_negative=sum(r['separation_at_load']<.044<=r['approach_distance']for r in x),
        estimate_false_positive=sum(r['estimated_separation']<.044<=r['separation_at_load']for r in x),
        estimate_false_negative=sum(r['separation_at_load']<.044<=r['estimated_separation']for r in x),
        toward_rear=sum(r['front_to_rear']for r in x),multi_source=sum(r['previous_sources']>1 for r in x))


def prior_path(a,i):
    if 'source_trajectory'in a:
        f=t4.UP/a['source_job']/(a['source_key']+'.npz');digest=a['source_trajectory']
    else:
        f=UP/t4.job(i)/(a['key']+'.npz');digest=a['trajectory_sha256']
    check(f.is_file() and sha(f)==digest,'T4 trajectory')
    return f,digest


def execute(env,i,start,profile,grid,mode):
    check(grid in SPECS and mode in [0,1],'intervention')
    fn=ct.CDLL(str(LIB)).t5_set;fn.argtypes=[ct.c_int]*3;fn.restype=None
    fn(*grid)
    try:return scoped(t4.trial,LIB=LIB)(env,i,start,profile,mode)
    finally:fn(*ORIGINAL)


def first_change(u,v):
    n=min(len(u),len(v))
    p=np.flatnonzero(np.any(u[:n]!=v[:n],axis=1))
    return int(p[0])if len(p)else None


def check_identity(i,profile,old,row,signals,z,expected):
    check(all(row[k]==old[k] for k in
       ['ticks','steps','stop','ctrl_hash','slip_m','work_J','progress_m','unverified_lifts','qualified','bookings']),
       'zero phase behavior')
    check(len(signals)==len(expected),'event count')
    for a,b in zip(signals,expected):
        check(all(a[k]==b[k]for k in a if k!='cell'),'deposition invariance')
    with np.load(prior_path(old,i)[0])as a:
        check(np.array_equal(a['state'],z[::5,:37]) and np.array_equal(a['command'],z[:,37:49]),'reference trace')
    return dict(parent=i,profile=profile,commands=row['ticks'],bookings=len(signals),original=old['ctrl_hash'])

def panel(out,i,profiles=None,specs=None):
    t=signed(i);source={(r['profile'],r['mode']):r for r in t['rows']}
    start=d4.initial('W2',w2,i)
    env=w2.sim.environment(LIB)
    requested=specs or SPECS
    check(requested[0]==ORIGINAL,'reference first')
    rows=[];actual=0;tests=[];cached={};events=[]
    for profile in profiles or CFG['profiles']:
        old=source[profile,0]
        with np.load(prior_path(old,i)[0])as f:original=f['command']
        original_events=[r for r in t['events']if r['mode']==0 and r['profile']==profile]
        if test_origin(i):
            a,e,z,*_=execute(env,i,start,profile,ORIGINAL,0)
            tests.append(check_identity(i,profile,old,a,e,z,original_events));actual+=1
        for grid in requested:
            pitch,dx,dy=grid
            name=f'{pitch}_{dx}{dy}'
            for mode in [0,1]:
                key=f'{profile}_{name}_{mode}'
                put(out/'live.json',dict(at=now(),completed=len(rows),parent=i,phase=key,planned=32))
                if grid==ORIGINAL:
                    ref=source[profile,mode];f,digest=prior_path(ref,i)
                    with np.load(f)as fv:delta=first_change(fv['command'],original)
                    a=dict(ref,producer='T4',alias=ref['key'],file_sha=digest,command_vs_original=delta)
                    scans=[r for r in t['events']if r['mode']==mode and r['profile']==profile]
                elif mode and not t4.triggers(visits,1):
                    a=dict(base,producer='identical_no_trigger',mode=1,alias=base['alias'],
                           first_changed_command=None,reused='no changed input')
                    scans=visits
                else:
                    row,scans,z,e,r,wet,lifts=execute(env,i,start,profile,grid,mode)
                    actual+=1;before=first_change(z[:,37:49],original)
                    if mode:
                        check(row['intervention']is not None,'clear triggered')
                        n=min(len(z),len(commands),row['intervention']//10)
                        check(np.array_equal(z[:n,:49],commands[:n,:49]),'effect precedes acquisition')
                        change=first_change(z[:,37:49],commands[:,37:49])
                    else:
                        visits=scans;commands=z[:,:49].copy();change=None
                    # Reuse saved motion only for the same material and the same physical outputs.
                    # Solver wall times and hidden cell numbers do not affect the physical identity.
                    v=hashlib.sha256()
                    for trace in (z[:,:116],z[:,117:],e[:,:20],e[:,24:],wet,r,lifts):v.update(trace.tobytes())
                    sig=(profile,v.hexdigest())
                    if sig in cached:
                        chosen,digest=cached[sig]
                    else:
                        chosen=key
                        digest=w2.store_trace(out/(key+'.npz'),z,e,r,wet,lifts)
                        cached[sig]=chosen,digest
                    a=dict(row,producer='T5',alias=chosen,file_sha=digest,command_vs_original=before,
                           first_changed_command=change,reused=None,signal_signature=sig[1])
                    if not mode:base=a
                check(a['parent']==i and a['input_sha']==old['input_sha']and a['profile']==profile,'parent')
                geo=geometry(scans)
                check(geo['n_cross']==a['other_leg'] and a['mode']==mode and len(scans)==a['bookings'],'geometry count')
                rows.append(dict(a,key=key,variant=name+'_'+str(mode),pitch=pitch,x_phase=dx,y_phase=dy,
                                 phase=name,**geo))
                # The original T4 branch events are referenced by their signed job, already stored once.
                if grid!=ORIGINAL and a['producer']=='T5':
                    events.extend(dict(e,key=key)for e in scans)
    return dict(parent=i,old_job=t4.job(i),old_data=sha(UP/t4.job(i)/'data.json'),checks=tests,
                rows=rows,events=events,physical=actual,new_files=len(cached))


def summary():
    groups=defaultdict(Counter);actual=0;checks=[];files=0
    for i in IDS:
        q=s.get(job(i));checks+=q['checks'];files+=q['new_files']
        check(q['old_data']==sha(UP/t4.job(i)/'data.json')and len(q['rows'])==32,'T5 rows')
        actual+=q['physical']
        check(q['physical']==sum(r['producer']=='T5'for r in q['rows'])+len(q['checks']),'simulation count')
        for r in q['rows']:
            g=groups[r['profile']+'/'+r['variant']]
            g.update(parents=1,complete=r['completed'],strict=r['qualified'],invalid=not r['numerical_ok'],
              changed_vs_original=r['command_vs_original']is not None,changed_vs_matched=r['first_changed_command']is not None,
              loaded=r['loaded_visits'],cross=r['n_cross'],overlap=r['disk44'],cross_to_back=r['toward_rear'])
    check(len(checks)==16 and len(groups)==32 and all(g['parents']==64 for g in groups.values()),'all profiles')
    return dict(groups=groups,checks=checks,new_files=files,physical_new=actual,paired_paths=2048,formal=False)


def run(out,row,rev):
    stage,*args=row['args']
    q=panel(out,args[0])if stage=='phase'else summary()
    put(out/'data.json',q)
    return dict(status='measured',positions=row['positions'],physical=q.get('physical',0),digest=sha(out/'data.json'))
