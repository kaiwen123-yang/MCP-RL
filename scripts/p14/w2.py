"""W2. Scenario assignment is independent of visited contacts, output and controller."""
from .common import *
from . import o_sim as sim,m_speed,s,j3,j2,gait_metrics as gait
from pathlib import Path
import numpy as np,itertools,hashlib
LABEL='P14W2';D=W/LABEL;GPU=False
PREFIX='P04-dev-PX14W2-'
PLAN=ROOT/'experiments/terrain_memory/p14/w2-protocol.json'
REG=PLAN.with_name('w2.json');CFG=read(PLAN);SCOPE=CFG['scope']
END=PREFIX+'summary'
LIB=ROOT/'work/walkwayW2/w2_trot.so'
IDS=sum([list(range(*r))for r in CFG['ids']],[])
T=CFG['ticks']
def table():
    t={}
    def surface(name,cat,mu,*,onset=1.e4,depth=0.,k=0.,L=0.,delta=0.,life=0.,solve=2,spatial=1):
        t[name]=dict(name=name,family=cat,cond=[mu,onset,depth,k],profile=[spatial,delta,.1,life,L],solve=solve)
    for n,(dry,wet) in enumerate(CFG['pairs'],1):
        for c,r in [('d',dry),('w',wet)]:surface(f't{n}{c}','tile',r)
    surface('plain','control',.5,spatial=0);surface('sham','control',.5)
    for n,delta in [(1,.15),(1,-.09),(4,.12),(4,-.12)]:
        surface(f't{n}'+('up'if delta>0 else 'down'),'speed',CFG['pairs'][n-1][1],delta=delta)
    surface('t1carry','carry',.15,life=.35)
    for name,mu in [('thin',.5),('mixed',.15)]:
        for method,b in [('old',0),('coupled',2)]:
            surface(name+'_'+method,'thin',mu,onset=78.,depth=.013,k=.00295,solve=b,spatial=0)
    surface('slow_mw','extrapolation',.5,onset=5.,depth=.18,k=.0016,L=500.,spatial=0)
    return t
MATERIAL=table()
def entry(i):return PREFIX+f'entry-{i}'
def job(i,g):return PREFIX+f'control-{i}-{g}'
def build():
    rows={}
    for i in IDS:add(rows,entry(i),'entry',['entry',i],1,ram=2.5,disk=1)
    for i,g in itertools.product(IDS,range(2)):
        add(rows,job(i,g),'control',['matrix',i,g],36,[entry(i)],ram=2,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=2,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),lib=sha(LIB),M=sha(m_speed.library),veto=j2.binding()['veto'],D2=CFG['D2'],G2=CFG['G2'])
def verify(t):check(t==dict(t,**binding()),'W2 artifact')
def await_inputs(t):
    check(len(set(IDS))==64 and not set(IDS)&set(j2.IDS) and not set(IDS)&set(j3.IDS),'new starts')
    a=BASE/('MCP-RL-p04-'+CFG['D2'][:12])/'work/p04'
    q=j2.signed(a,CFG['D2'],'P04-dev-PX14D2-summary')
    rm=[v for v in q['scores']if v['split']=='within' and v['mass']==1.05 and v['water']=='mw'and v['model']=='coupled_hardening']
    check(len(rm)==10 and all((v['onset'],v['mobility'],v['hardening'])==(5.,.0016,500.)for v in rm),'external slow anchor')
    j2.params()
def priority(r):
    a,*b=r['args'];return (dict(matrix=0,entry=1,summary=2)[a],b[0] if b else -1,b[-1]if b else -1)
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    return len(active)<int(os.getenv('P14_CPU_WORKERS','15'))
def spec(i):
    j=IDS.index(i);block=j//16
    rng=np.random.default_rng(CFG['seed']+block)
    a,b=divmod(int(rng.permutation(16)[j%16]),4)
    return dict(parent=i,block=block,speed=CFG['speeds'][a],route=b,mission=CFG['tasks'][b],
        layout=CFG['layouts'][(a+b+block)%4],frac=float(np.random.default_rng(CFG['seed']+300+i).uniform(.21,.84)),
        bend=(1 if (a+block)%2 else -1))
def commands(d,n=T):
    # Parameters reflect the assigned task. No plant readout, pilot or touch enters here.
    t=.002*np.arange(n)
    def ramp(x):
        x=np.clip(x,0.,1.)
        return x*x*(3.-2.*x)
    v=.18+(d['speed']-.18)*ramp(t/3.2)
    if d['route'] in (2,3):v*=1.-.55*(ramp((t-4.)/1.25)-ramp((t-6.)/1.25))
    p=np.clip((t-3.)/4.5,0.,1.)*np.pi
    amp=d['bend']*.40 if d['route']in(1,3)else 0.
    return np.c_[v,amp*np.sin(p)**2,amp*np.pi/4.5*np.sin(2*p)]
def geometry(d,q0,ref):
    span=float(.002*np.sum(ref[:,0]*np.cos(ref[:,1])))
    x0=float(q0[1])+(-.6 if d['layout']=='from_entry'else d['frac']*span)
    length={'tile_0.36':.36,'lane_1.1':1.10,'corridor_to_end':span+.9,'from_entry':span+1.6}[d['layout']]
    return x0,length
def params(arm,speed,env,n):
    q=j3.configure('base' if arm=='base'else 'both',speed,'normal',env);q['n']=n
    if arm=='period':
        control=sim.config(q['controller'])
        control[0:2]=[.2,.05];q['controller']=control
    return q
def invoke(args,d,initial,m,ref,actions=(0,0,0),arm_time=3.35):
    n=args['n'];V=d['speed']
    pos,L=geometry(d,initial[0],ref)
    if m['name']=='plain':L=0.
    audit=np.zeros((n,32))
    a,z,e,r=sim.run(**args,start=initial,parent=d['parent'],route=d['route'],commands=ref,
             pre=actions[0],post=actions[1],policy=[actions[2],m['solve'],0],arm_after=arm_time,
             terrain='hard',map_params=m['cond'],length=L,offset=pos-(.68+1.9*V),
             walkway=m['profile'],material_log=audit)
    audit=audit[:len(z)]
    check(np.isfinite(audit).all()and np.min(audit)>=-1.e-8 and e[-1,186]==0,'ground telemetry')
    a.update(x0=pos,length=L)
    return a,z,e,r,audit
def measure(a,z,e,r,wet):
    lifts=s.audit(a,z,e)
    timed=wet[:,16:20].sum(1)>0.
    blocked=(a['stop']is not None)
    done=(a['ticks']==len(r)) and not blocked
    speed=a['speed'];peak=lambda x:float(x.max())
    corrected=max(float(e[-1,184]),float(e[-1,188]))
    a.update(covered=bool(timed.any()),transfer_tick=int(timed.argmax())if timed.any()else None,completed=bool(done),
        before_exposure=bool(blocked and not timed.any()),overlap_impulse=float(wet[:,:4].sum()),contact_duration=float(wet[:,16:20].sum()),
        carry_duration=float(wet[:,20:24].sum()),cone_changes_Ns=float(wet[:,28:].sum()),
        approximate_sliding_work_J=float(wet[:,12:16].sum()),numerical_ok=corrected<=1.e-5,
        rate_error=corrected,extra_sweeps=int(e[-1,190]),mean_mu=float(wet[:,8:12].sum()/wet[:,24:28].sum())if wet[:,24:28].sum()>0 else None,
        base_height_sd=float(z[:,2].std()),base_rp_rate=float(np.mean(np.sum(z[:,22:24]**2,axis=1))**.5),
        reference_speed_mean=float(r[:,0].mean()),total_requested_T=float(len(r)*.002),
        actual_T=float(len(z)*.002),speed_criterion=float(.1*speed),
        path_footload_peak=peak(e[:,12:16]),loss_wait=bool(a['event']>=0 and a['consumed']<0))
    a['geometric_end']=float(z[-1,0]);a['numerical_strict']=bool(a['qualified']and a['numerical_ok'])
    return lifts
def store_trace(path,z,e,r,wet,lifts):
    np.savez_compressed(path,state=z[::5,:37],stride=5,command=z[:,37:49],ref=r[::5],
        checks=z[:,112:128].astype('f4'),events=z[:,73:88].astype('f4'),loads=e[:,12:16].astype('f4'),
        estimate=e[:,:12].astype('f4'),clock=e[:,24:35].astype('f4'),history=e[:,240:256].astype('f4'),
        correction=e[:,224:240].astype('f4'),foot=z[::5,100:112].astype('f4'),patch=e[:,36:61].astype('f4'),
        boundary=e[:,180:191].astype('f4'),material=wet.astype('f4'),lifts=lifts)
    return sha(path)
def matrix(out,i,start,g):
    d=spec(i);ref=commands(d);env=sim.environment(LIB)
    arms={k:params(k,d['speed'],env,T) for k in CFG['modes']}
    rows=[];pace=[]
    for k,m in enumerate(list(MATERIAL.values())[12*g:12*g+12]):
        for variant,p in arms.items():
            act=m['name']+'_'+variant
            put(out/'live.json',dict(at=now(),phase=act,completed=len(rows),planned=36))
            a,z,e,r,w=invoke(p,d,start,m,ref)
            lifts=measure(a,z,e,r,w)
            a.update(variant=variant,profile=m['name'],family=m['family'],key=act,
                trajectory_sha256=store_trace(out/(act+'.npz'),z,e,r,w,lifts))
            rows.append(a)
            for t in (200,400,600):
                if len(z)>=5*(t+200):
                    pace.append(dict(parent=i,key=act,profile=m['name'],variant=variant,start=t/100.,
                        **gait.sim_window(z[::5,:37],e[::5,12:16],z[::5,73:88],t)))
    for v in arms:
        one,two=('t5d','t5w')if g==0 else ('plain','sham')
        x,y=[next(a for a in rows if a['profile']==m and a['variant']==v)for m in (one,two)]
        check(all(x[k]==y[k]for k in ('ctrl_hash','ticks','stop','rmse','slip_m')),'null intervention')
    return dict(parent=i,assigned=d,entered=True,rows=rows,gait=pace,physical=len(rows))
def read_state(i):
    a=s.get(entry(i))
    if not a['entered']:return None
    p=W/entry(i)/'integration.npz'
    check(sha(p)==a['state'],'entry digest')
    with np.load(p)as z:return z['q0'],z['state']
def report():
    seen=[];missed=[];stats={}
    for i in IDS:
        a=s.get(entry(i))
        if not a['entered']:missed.append(i);continue
        seen.append(a['state'])
        for k in range(2):
            q=s.get(job(i,k))
            check(q['physical']==36 and q['assigned']==spec(i),'balanced')
            for u in q['rows']:
                rk=u['profile']+'_'+u['variant']
                r=stats.setdefault(rk,dict(n=0,covered=0,qualified=0,numerical_ok=0,completed=0,motion=0,unverified=0,lifts=0))
                for f in ['covered','qualified','numerical_ok','completed']:r[f]+=int(u[f])
                r['n']+=1;r['motion']+=int(u['success']);r['unverified']+=u['unverified_lifts'];r['lifts']+=u['lift_requests']
    check(len(set(seen))==len(seen)and all(r['n']==len(seen)for r in stats.values()),'entry uniqueness and completeness')
    return dict(table=stats,entries=len(seen),omissions=missed,formal=False)
def run(out,row,rev):
    kind,*args=row['args'];n=0
    if kind=='entry':
        from .m_run import fresh
        i=args[0];a=fresh(out,i);n=1
        data=dict(parent=i,entered=a is not None,state=sha(out/'integration.npz')if a else None)
    elif kind=='matrix':
        i,g=args;state=read_state(i)
        data=matrix(out,i,state,g)if state else dict(parent=i,entered=False,physical=0,rows=[],gait=[])
        n=data['physical']
    else:data=report()
    put(out/'data.json',data)
    return dict(status='measured'if data.get('entered',True)else'no_entry',positions=row['positions'],physical=n,digest=sha(out/'data.json'))
