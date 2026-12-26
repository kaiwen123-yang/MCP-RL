"""C2: retained ground truths and paired recovery interventions after the same commitment."""
from .common import *
from . import j2,s,p,o_sim as sim
from .report_round import pair,difference
import numpy as np
LABEL='P14C2'
D=W/LABEL
PREFIX='P04-dev-PX14C2-'
PLAN=ROOT/'experiments/terrain_memory/p14/c2-protocol.json'
REG=PLAN.with_name('c2.json')
CFG=read(PLAN)
SCOPE=CFG['scope']
GPU=False
LIB=ROOT/'work/recoverC2/c2_trot.so'
JW=BASE/('MCP-RL-p04-'+CFG['J2'][:12])/'work/p04'
END=PREFIX+'summary'
def job(i):return PREFIX+'control-'+str(i)
def build():
    rows={}
    for i in j2.IDS:add(rows,job(i),'control',['recover',i],29,ram=1.5,disk=1)
    add(rows,END,'summary',['summary'],0,list(rows),ram=1.5,disk=1)
    return rows
def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),kernel=sha(LIB),J2=CFG['J2'],J2_registry=sha(j2.REG),veto=j2.binding()['veto'])
def verify(d):check(all(d[k]==x for k,x in binding().items()),'C2 seal')
def await_inputs(report):
    b=read(JW/j2.LABEL/'boundary.json')
    check(b['source']==report['J2'] and b['registry']==report['J2_registry']and b['veto']==report['veto'],'J2 boundary')
def priority(r):return r['args']
def group(r):return r['kind']
def admit(r,active,tasks,rows):
    src=read(JW/j2.LABEL/'latest.json')
    if len(active)+len(src.get('active',[]))>=int(os.getenv('P14_CPU_WORKERS','15')):return False
    if r['kind']=='summary':return True
    i=r['args'][1]
    return all((PUB/'complete'/(k+'.json')).exists()for k in (j2.entry(i),j2.job(i)))or (JW/j2.LABEL/'complete.json').exists()
def source(i):
    d=j2.signed(JW,CFG['J2'],j2.job(i))
    if not d.get('entered'):return None
    q=j2.signed(JW,CFG['J2'],j2.entry(i));f=JW/j2.entry(i)/'integration.npz'
    check(sha(f)==q['state'],'entry')
    with np.load(f)as a:state=a['q0'],a['state']
    prior=[v for v in d['rows']if v['pre']==v['post']==v['swing']==0]
    check(len(prior)==4 and d['identity'],'original control')
    return state,d['spec'],d['x0'],prior
def annotate(r,mode):
    r.update(variant=mode,scene=p.FAMILIES[r['field']],stage='first'if r['parent']<16216 else 'later',
            reached_handover=bool(r['swing_tick']>=0),override_count=r.get('override_count',0))
    return r
def physical(out,i,smoke=False):
    data=source(i)
    if data is None:return dict(arms=[],reason='no entry',parent=i,physical=0)
    state,spec,x0,old=data
    _,base=j2.setup(i,state,LIB,spec)
    def evaluate(h,mode):
        return sim.run(**base,policy=[0,mode],**j2.terrain(spec,h,x0))
    h=i%4
    v,*_=evaluate(h,0)
    check(all(v[k]==old[h][k]for k in ('event','decision','consumed','ctrl_hash','ticks','stop','slip_m')),'C2 sentinel')
    count=1;arms=[]
    for h in ([2]if smoke else range(4)):
        b=old[h];k=j2.job(i)
        f=JW/k/(b['key']+'.npz')
        check(sha(f)==b['trajectory_sha256']and h==b['field'],'J2 source')
        with np.load(f)as r:original=r['command'];prior_state=r['state']
        arms.append(annotate(dict(b,source_job=k,borrowed=True),0))
        for mode in range(1,8):
            name=f'h{h}_m{mode}'
            put(out/'live.json',dict(phase=name,at=now(),completed=count,planned=29))
            a,z,e,r=evaluate(h,mode)
            a['qualified'],a['utility']=p.loss(a)
            check(all(b[key]==a[key]for key in ('event','decision','consumed')),'branch clock')
            n=min(len(z),len(original));td=a['consumed']
            diff=np.flatnonzero(np.any(z[:n,37:49]!=original[:n],axis=1))
            change=int(diff[0])if len(diff)else -1
            prefix=max(0,td)
            check(change<0 or 0<=td<=change,'influence before choice')
            check(np.array_equal(prior_state[:(prefix+4)//5],z[:prefix:5,:37]),'initial states')
            if td<0:check(a['ctrl_hash']==b['ctrl_hash'],'closed slot')
            idx=np.flatnonzero(e[:,61]>0)
            if len(idx):
                check(mode&1 and np.all(z[idx,74]==1) and np.all(e[idx,248:251]==1) and np.all(e[idx,247]==0),'override condition')
            check(mode&2 or not e[:,62].any(),'allocation')
            check(mode&4 or not e[:,63].any(),'posture')
            permitted=s.audit(a,z,e)
            timing=int(e[-1,251])
            a.update(borrowed=False,field=h,key=name,swing_tick=timing,first_command=change,arm_tick=int(e[-1,25]),
                 override_count=len(idx),overrides_without_verified_support=int(sum(v[7]==0 and int(v[0])in idx for v in permitted)),
                 transfer_ticks=int(e[:,62].sum()),height_reduction_mm=float(e[:,63].max()*1000),
                 command_lag_ms=2*(change-td)if change>=0 else None,slot=td>=0)
            file=out/(name+'.npz')
            np.savez_compressed(file,state=z[::5,:37],stride=5,command=z[:,37:49],ref=r[::5],checks=z[:,112:128].astype('f4'),
                   events=z[:,73:88].astype('f4'),clock=e[:,24:35].astype('f4'),loads=e[:,12:16].astype('f4'),
                   estimate=e[:,:12].astype('f4'),patch=e[:,36:61].astype('f4'),history=e[:,240:256].astype('f4'),
                   intervention=e[:,61:64].astype('f4'),lifts=permitted)
            a['trajectory_sha256']=sha(file);count+=1;arms.append(annotate(a,mode))
    return dict(parent=i,physical=count,replica=v['ctrl_hash'],arms=arms)
def tally(rows):
    by={}
    for mode in range(8):
        r=[q for q in rows if q['variant']==mode]
        if not r:continue
        by[str(mode)]=dict(n=len(r),eligible_slot=sum(v['slot']for v in r),
           exchanges=sum(v['reached_handover']for v in r),strict=sum(v['qualified']for v in r),
           per_field=[sum(v['qualified']and v['field']==h for v in r)for h in range(4)],
           motion=sum(v['success']for v in r),joint=sum(v['stop']=='joint_range'for v in r),
           n_override=sum(v['override_count']for v in r),override_wrong=sum(v.get('overrides_without_verified_support',0)for v in r),
           bad_lifts=sum(v['unverified_lifts']for v in r),lifts=sum(v['lift_requests']for v in r),
           pair=pair(rows,mode,0)if mode else None)
    return by
def report(groups):
    rows=[q for g in groups for q in g['arms']]
    total=tally(rows)
    out=dict(formal=False,admitted=[],actual=len(rows),total=total,first=tally([r for r in rows if r['stage']=='first']),
               later=tally([r for r in rows if r['stage']=='later']))
    if not rows:return out
    for k,v in total.items():
        ref=total['0'];field=np.subtract(v['per_field'],ref['per_field'])
        if (v['n']==192 and v['strict']>=ref['strict']+6 and sum(field[:2])>=-1 and v['bad_lifts']<=ref['bad_lifts'] and max(field[2:])>=1):
            out['admitted'].append(int(k))
    out['effects']={str(bit):[pair(rows,k+bit,k)for k in range(8)if not k&bit] for bit in (1,2,4)}
    return out
def run(out,row,rev):
    if row['kind']=='summary':data=report([s.get(k)for k in row['needs']]);count=0
    else:
        data=physical(out,row['args'][1]);count=data['physical']
        check(count in (0,29),'C2 completion')
    put(out/'data.json',data)
    return dict(status='measured' if not data.get('reason')else 'no_entry',physical=count,positions=row['positions'],digest=sha(out/'data.json'))
