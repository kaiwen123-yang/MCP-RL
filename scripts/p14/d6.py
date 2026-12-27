"""No intervention. Reproduce W2 trajectories and J4 post-0 paths with contact-only observations."""
from .common import *
from . import s,w2,j4,j4_core as core,d4,j2,b4_table as tab
import ctypes as ct,numpy as np
from collections import Counter
from functools import partial

LABEL='P14D6'
D=W/LABEL;GPU=False
PREFIX='P04-dev-PX14D6-'
PLAN=ROOT/'experiments/terrain_memory/p14/d6-protocol.json'
REG=PLAN.with_name('d6.json');CFG=read(PLAN);SCOPE=CFG['scope']
END=PREFIX+'summary'
WALK=ROOT/'work/kinematicD6/w2_trot.so'
PROBE=ROOT/'work/stimulusD6/w2_trot.so'
simulator=partial(core.rollout,library=PROBE)
JB=list(j4.IDS[::2])
ALIASES={'t5w':'t5d','sham':'plain'}
NAMES=['contact_s','normal_Ns','pole_m','point_m','center_m','positive_m','over5_m','over15_m',
       'over30_m','x_Ns','y_Ns','shear_Ns','negative_work_J','positive_work_J','abs_upper_work_J',
       'cone90_s','over15_s','capacity_Ns','normal_times_speed_J','pole15_m']


def job(lane,i):return PREFIX+f'control-{lane}-{i}'


def build():
    rows={}
    for i in w2.IDS:add(rows,job('w',i),'control',['w',i],44,ram=2.5,disk=1)
    for i in JB:add(rows,job('j',i),'control',['j',i],24,ram=2.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(plan_hash=sha(PLAN),walk=sha(WALK),probe=sha(PROBE),original_w=sha(w2.REG),
        original_j=sha(j4.REG),veto=j2.binding()['veto'])
def verify(t):check(t==dict(t,**binding()),'D6 source')
def await_inputs(t):
    for folder,lane,tag in [(tab.DATES,'J4','j'),(d4.path('W2')/w2.LABEL,'W2','w')]:
        q=read(folder/'boundary.json')
        check(q['source']==CFG[lane]and q['registry']==t['original_'+tag]and q['veto']==t['veto'],'prior')
    check(len(w2.IDS)==64 and len(JB)==64 and sorted(i+a for i in JB for a in range(2))==j4.IDS,'design')
    check(not set(j4.IDS)&set(core.TEST) and len(w2.MATERIAL)==24 and core.PRE==[0,3,7],'split')
def priority(r):return r['args']
def admit(r,active,tasks,rows):
    if r['kind']=='summary':return True
    if len(active)>=int(os.getenv('P14_CPU_WORKERS','2')):return False
    mode,i=r['args']
    if mode=='w':return True
    return all((tab.DATES/'accepted'/(j4.job(k,h)+'.json')).is_file()for k in (i,i+1)for h in range(4))


def record(lib,len_r,fn,*args):
    arr=np.zeros((len_r,4,22))
    call=ct.CDLL(str(lib)).d6_set
    call.argtypes=[ct.c_void_p];call.restype=None
    call(arr.ctypes.data)
    try:out=fn(*args)
    finally:call(None)
    return out,arr[:len(out[1])]


def totals(arr,z,e):
    check(np.isfinite(arr).all()and len(arr)==len(z)==len(e),'length')
    # The kinematic pole in the old metric is the same physical acceleration-stage velocity.
    check(np.max(abs(arr[:,:,2].sum(1)-z[:,117]))<1.e-10,'pole reproduction')
    normal=e[:,128:168].reshape(-1,10,4).sum(1)*.0002
    check(np.max(abs(normal-arr[:,:,1]))<1.e-8,'substep impulses')
    y=arr[:,:,:20].sum((0,1))
    check(np.min(y[[0,1,2,3,4,5,6,7,8,11,12,13,14,15,16,17,18,19]])>=-1.e-8,'sign')
    check(np.max(np.diff(y[3:9][[0,2,3,4,5]]))<1.e-8 and y[12]+y[13]<=y[14]+1.e-7,'nested and work')
    check(y[15]<=y[16]+1.e-9 and y[16]<=y[0]+1.e-9,'cone duration')
    out=dict(zip(NAMES,map(float,y)))
    out.update(max_point_difference=float(arr[:,:,20].max()),max_cone_violation=float(arr[:,:,21].max()),
        cone90_fraction=float(y[15]/y[16])if y[16]>0. else None)
    return out


def verify_record(old,folder,src,a,z,e,arr):
    names=['ticks','steps','stop','ctrl_hash','progress_m','slip_m','input_sha','work_J']
    check(all(a[q]==old[q]for q in names),'source numbers')
    f=folder/src/(old.get('saved_as',old['key'])+'.npz')
    check(sha(f)==old['trajectory_sha256'],'source')
    with np.load(f)as v:
        check(np.array_equal(v['state'],z[::5,:37]) and np.array_equal(v['command'],z[:,37:49]),'commands')
        check(np.array_equal(v['loads'],e[:,12:16].astype('f4')),'contact trace')
    info=totals(arr,z,e)
    check(abs(info['pole_m']-a['slip_m'])<1.e-7,'pole sum')
    fields=['parent','key','variant','pre','profile','speed','input_sha','trajectory_sha256','ctrl_hash','ticks',
        'stop','completed','qualified','progress_m','slip_m','rmse','work_J','unverified_lifts','numerical_ok']
    r={k:old[k]for k in fields if k in old}
    r.update(info,source_job=src)
    for metric in ['pole_m','point_m','positive_m','over5_m','over15_m','over30_m','center_m']:
        r[metric+'_per_m']=r[metric]/a['progress_m'] if a['progress_m']>.05 else None
        r[metric+'_strict3']=bool(old['qualified']and a['progress_m']>.05 and r[metric+'_per_m']<=.03)
    return r


def walk(out,i):
    rows=[];steps=0
    d=w2.spec(i);start=d4.initial('W2',w2,i);ref=w2.commands(d);env=w2.sim.environment(WALK)
    for g in range(2):
        src=w2.job(i,g)
        q=d4.signed('W2',src)
        check(q['entered']and q['assigned']==d,'W2 conditions')
        for old in q['rows']:
            p=old['profile'];arm=old['variant']
            if arm not in CFG['modes']or p in ALIASES:continue
            put(out/'live.json',dict(at=now(),phase=old['key'],planned=44,completed=steps))
            args=w2.params(arm,d['speed'],env,w2.T)
            (a,z,e,_,_),arr=record(WALK,len(ref),w2.invoke,args,d,start,w2.MATERIAL[p],ref)
            steps+=1
            for original in q['rows']:
                if ALIASES.get(original['profile'],original['profile'])!=p or original['variant']!=arm:continue
                v=verify_record(original,d4.path('W2'),src,a,z,e,arr)
                rows.append(dict(v,authority=old['key'],alias=old['key']!=original['key']))
    check(steps==44 and len(rows)==48,'W2 denominator')
    return dict(rows=rows,physical=steps)


def event(a,z,e,arr):
    t=a['event'];f=a['watch'];o=dict(time=t,foot=f,decision=a['decision'],legal=a['consumed']>=0,
            exposed=bool(a.get('contact_on_strip')),pulse=int(a.get('stimulated_ticks',0)))
    if t<0:return o
    check(f in (0,1),'front foot')
    q=e[t,115:119];h=np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
    unit=np.array([np.cos(h),np.sin(h)]);o['yaw']=float(h)
    for n in (3,4):
        if t+n>len(z):continue
        end=t+n
        a0=arr[t:end,f,:].sum(0)
        requested=z[t:end,88+3*f:91+3*f].mean(0)
        th=.002*n
        o.update({'forward_'+str(2*n)+'ms_N':float(a0[9:11]@unit/th),
                  'normal_'+str(2*n)+'ms_N':float(a0[1]/th),
                  'requested_'+str(2*n)+'ms_N':float(requested[:2]@unit),
                  'dissipation_'+str(2*n)+'ms_J':float(a0[12]),
                  'slip_'+str(2*n)+'ms_m':float(a0[3]),'loaded_'+str(2*n)+'ms_s':float(a0[16])})
        if n==4:check(abs(a0[1]-a['prior_impulse_Ns'])<1.e-7,'J4 nominal integral')
    if t+3<len(z):
        s=e[t+3,168+3*f:171+3*f]
        o.update(inferred_forward_N=float(s[:2]@unit),inferred_normal_N=float(e[t+3,4+f]),
                prior_interval_forward_N=float(arr[t+2,f,9:11]@unit/.002))
    return o


def probe(out,i):
    rows=[];missing=[];env=w2.sim.environment(PROBE)
    for k in (i,i+1):
        v=tab.signed(j4.entry(k))
        if not v['entered']:missing.append(k);continue
        f=tab.UP/j4.entry(k)/'integration.npz'
        check(sha(f)==v['state'],'integration')
        with np.load(f)as z:start=z['q0'],z['state']
        d,m,r=core.scene(k)
        for h in range(4):
            src=j4.job(k,h);prior=tab.signed(src)
            for y in (0,6,12):
                old=prior['rows'][y]
                put(out/'live.json',dict(at=now(),phase=[k,h,y],planned=24,completed=len(rows)))
                check(old['pre']==core.PRE[y//6]and old['assigned_post']==0,'J4 controls')
                (a,z,e,ref,wet,lifts,t,consequences),arr=record(PROBE,len(r),simulator,env,start,d,m[h],r,core.config(old['pre'],0))
                check(core.hash_array(t[:core.FEATURES])==old['actor_hash'],'same packet')
                v=verify_record(old,tab.UP,src,a,z,e,arr)
                rows.append(dict(v,**event(a,z,e,arr),split='train'if k in core.TRAIN else'validation'))
    check(len(rows)+len(missing)*12==24,'J4 denominator')
    return dict(rows=rows,missing=missing,physical=len(rows))


def report():
    counts=Counter()
    for lane,ids in [('w',w2.IDS),('j',JB)]:
        for i in ids:
            a=s.get(job(lane,i))
            counts[lane+'_physical']+=a['physical']
            counts[lane+'_logical']+=len(a['rows'])
            counts[lane+'_missing']+=len(a.get('missing',[]))
    return dict(coverage=counts,formal=False,new_assignments=0)


def run(out,row,rev):
    key,*args=row['args']
    obj=walk(out,*args)if key=='w'else probe(out,*args)if key=='j'else report()
    put(out/'data.json',obj)
    return dict(status='measured',physical=obj.get('physical',0),positions=row['positions'],digest=sha(out/'data.json'))
