"""B5 conditional joint actors. Frozen U5 serving trajectories and weights are never edited."""
from .common import *
from . import b5_control as c,b5_learn as fit,u5,u6,c6,b4_table as data,w2,j2,s
from p09.reward import scoped
import numpy as np
from collections import Counter,defaultdict

LABEL='P14B5';D=W/LABEL;PREFIX='P04-dev-PX14B5-';GPU=True
PLAN=fit.PLAN;REG=PLAN.with_name('b5.json');CFG=fit.CFG;SCOPE=CFG['scope']
SEEDS=u5.CFG['paired_seeds']
IDS=c.IDS
GATE=PREFIX+'gate';PACK=PREFIX+'freeze';VAL=PREFIX+'validation';END=PREFIX+'summary'


def model(seed):return PREFIX+'fit-'+str(seed)
def job(i):return PREFIX+'control-'+str(i)


def build():
    rows={}
    add(rows,GATE,'report',['gate'],0,ram=2,disk=1)
    for seed in SEEDS:add(rows,model(seed),'fit',['fit',seed],0,[GATE],gpu=4096,ram=4,disk=1)
    add(rows,PACK,'report',['pack'],0,[model(i)for i in SEEDS],ram=3,disk=1)
    add(rows,VAL,'report',['validation'],0,[PACK],ram=4,disk=1)
    for i in IDS:add(rows,job(i),'control',['rollout',i],1+len(c.configs())*4,[PACK],ram=4,disk=2)
    add(rows,END,'summary',['summary'],0,[GATE],ram=3,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)


def binding():
    return dict(protocol=sha(PLAN),U5=CFG['U5'],U6=CFG['U6'],registry_U5=sha(u5.REG),
                registry_U6=sha(u6.REG),registry_C6=sha(c6.REG),actor=sha(data.PLAN),M=sha(w2.m_speed.library),
                lib=sha(c.LIB),veto=j2.binding()['veto'])


def await_inputs(t):
    check(c6.CFG['U5']==u6.CFG['U5']==CFG['U5'] and u5.CFG['B4']==CFG['B4'],'upstream')
    for lane in ['U5','U6','C6']:
        stage=read(BASE/('MCP-RL-p04-'+CFG[lane][:12])/'work/p04'/('P14'+lane)/'boundary.json')
        check(stage['source']==CFG[lane]and stage['registry']==t['registry_'+lane] and stage['M']==t['M']
              and stage['veto']==t['veto'],'prior versions')
        if lane=='U6':check(stage['lib']==t['lib'],'identical execution')
    check(CFG['budget']==u5.CFG['delivery_budget']==2 and len(SEEDS)==len(set(SEEDS))==5,'paired seeds')
    for k in ['actor_updates','temperature','penalty']:check(CFG[k]==data.CFG[k],'training settings')
    check(CFG['temperature']==u5.policy.CFG['temperature']and CFG['penalty']==u5.policy.CFG['feedback_penalty'],'application units')
    check(len(IDS)==32 and IDS.start==u6.IDS.stop and not set(IDS).intersection(
          [*u5.TRAIN,*u5.VAL,*u5.TEST,*u6.IDS,*c6.NEW,*w2.IDS,*u6.h5.IDS,*u6.g4.IDS,*u6.w4.IDS,
           *u6.l4.IDS,*u6.e5.IDS,*u6.j4_core.TEST,*u6.j4_core.TRAIN,*u6.j4_core.VAL]),'new entries')
    a=c.configs();parts=list(c.contrasts())
    check(len(a)==43 and len(parts)==len(set(parts))==48 and all(i in a and j in a and i!=j for i,j,_ in parts),'arms')
    check(all(set(m)<=set(a)and sum(m.values())==0 for _,m in c.integrals()),'contrasts')


def verify(t):check(t==dict(t,**binding()),'B5 binding')


def priority(row):
    stage,*args=row['args']
    return (['gate','fit','pack','validation','rollout','summary'].index(stage),args)


def available(key):
    if c6.ready(key):return True
    q=read(c6.UP/u5.LABEL/'status.json')
    check(q['source']==CFG['U5'],'donor')
    return q['tasks'][key]['stage']in ('error','blocked','not_selected')


def before_admission(rows,tasks):
    if tasks[GATE]['stage']=='done'and not s.get(GATE)['enabled']:
        for key,v in tasks.items():
            if key not in (GATE,END) and v['stage']=='new':
                v.update(stage='not_selected',reason='U5 opportunity threshold not met')


def admit(row,active,tasks,rows):
    stage,*args=row['args']
    if stage=='gate':return available(u5.GATE)
    if stage=='fit':
        return sum(v['cost'][2]>0 for v in active)<2 and available(u5.model(CFG['budget'],args[0]))
    if stage=='pack':return available(u5.PACK)
    if stage=='summary':
        return all(v['stage']in ('done','not_selected','error','blocked')for key,v in tasks.items()if key!=END)
    return len(active)<int(os.getenv('P14_CPU_WORKERS','3'))


def dataset(which):
    key,ids=(u5.GATE,u5.TRAIN)if which=='train'else(u5.OUTER,u5.VAL)
    item=c6.signed(key)
    return scoped(data.unpack,REV=CFG['U5'])(c6.UP/key,item,ids)


def gate():
    a=c6.signed(u5.GATE)
    t=dataset('train');enabled=a['summary']['eligible']
    check(a['rows']==len(t['parents'])*72 and list(t['parents'])==[r[0]for r in a['identities']],'gate')
    return dict(enabled=bool(enabled),from_sha256=a['sha256'],evidence=a['summary'],version=CFG['U5'])


def fit_one(out,seed):
    g=s.get(GATE);check(g==gate() and g['enabled'],'training authorization')
    t=dataset('train')
    key=u5.model(CFG['budget'],seed);info=c6.signed(key)
    check(info['budget']==CFG['budget'] and info['seed']==seed and
          info['training_parents']==t['parents'].tolist() and list(info['methods'])==data.CFG['methods'],'fit source')
    root=c6.UP/key
    for name,digest in info['files'].items():check(sha(root/name)==digest,'locked forecast')
    with np.load(root/'actor.npz')as a:mask,fold=a['selection'],a['folds']
    with np.load(root/'oof.npz')as d:pred={k:d[k]for k in d.files}
    q=fit.train(out,t,mask,pred,fold,seed)
    return dict(q,donor=key,donor_files=info['files'],training_sha256=g['from_sha256'])


def pack(out):
    signed=c6.pack()
    check(signed['enabled']and signed['upstream']==CFG['U5'],'original actor')
    proof=c6.signed(u5.PACK)
    rows=[];sources=[]
    for seed in SEEDS:
        key=model(seed);r=s.get(key);f=W/key/'actor.npz'
        check(r['learned']==sha(f) and r['seed']==seed and r['training_parents']==proof['training_parents']
              and r['donor_files']['actor.npz']==proof['models'][len(rows)],'same labels and actor seeds')
        with np.load(f)as v:one={k:v[k]for k in v.files}
        check(set(one)=={stage+'_'+k for k in CFG['training']for stage in ['pre','post']},'keys')
        rows.append(one);sources.append(sha(f))
    assembled={k:np.stack([r[k]for r in rows])for k in rows[0]}
    check(all(np.isfinite(v).all()for v in assembled.values()),'ensemble')
    f=out/'joint.npz';np.savez_compressed(f,**assembled)
    return dict(digest=sha(f),source=CFG['U5'],reference=proof['digest'],models=sources,seeds=SEEDS,
          excluded_states=proof['excluded_states'],training_parents=proof['training_parents'])


def parameters():
    r=s.get(PACK);actors={}
    for f,digest in [(W/PACK/'joint.npz',r['digest']),(c6.UP/u5.PACK/'policy.npz',r['reference'])]:
        check(sha(f)==digest,'actor file')
        with np.load(f)as v:
            check(not set(v.files)&set(actors),'namespace')
            actors.update({k:v[k]for k in v.files})
    return actors


def validation():
    t=dataset('validation')
    q=s.get(PACK)
    check(set(t['parents']).isdisjoint(q['training_parents']),'outside training')
    p=parameters()
    rows=c.lookup(t,p)
    by_seed=[]
    for j,seed in enumerate(SEEDS):
        subset={k:v[j:j+1]for k,v in p.items()if k.startswith(('pre_','post_'))}
        by_seed+= [dict(r,seed=seed)for r in c.lookup(t,subset)]
    return dict(freeze=q['digest'],parents=t['parents'].tolist(),rows=rows,by_seed=by_seed,table_only=True)


def panel(out,i):
    from .m_run import fresh
    check(i in IDS,'population')
    q=s.get(PACK);models=parameters();start=fresh(out,i)
    if start is None:return dict(parent=i,entered=False,groups=[],physical=1)
    key=sha(out/'integration.npz')
    check(key not in q['excluded_states'],'fresh state')
    n=1;groups=[]
    for h in range(4):
        d=out/('field-'+str(h));d.mkdir()
        put(out/'live.json',dict(at=now(),phase='joint',parent=i,field=h,physical=n))
        v=c.matrix(d,i,h,start,models,True)
        groups.append(v);n+=v['physical']
    check(n==173,'executed programs')
    return dict(parent=i,entered=True,state=key,groups=groups,physical=n)


def summary():
    gate0=s.get(GATE)
    if not gate0['enabled']:
        return dict(enabled=False,gate=gate0,physical=0,fits=0,formal=False)
    actors=s.get(PACK);val=s.get(VAL)
    check(val['freeze']==actors['digest'],'freeze before validation')
    seen=set();missing=[];campaign=0;counts=defaultdict(Counter);comparisons=defaultdict(Counter)
    for i in IDS:
        key=job(i);v=s.get(key);campaign+=v['physical']
        if not v['entered']:missing.append(i);continue
        check(v['state']not in seen and sha(W/key/'integration.npz')==v['state'],'distinct entry')
        seen.add(v['state'])
        check(len(v['groups'])==4,'complete assignment')
        for h,g in enumerate(v['groups']):
            check(g['assignment']==c.scene(i)[0] and g['source']==sha(W/key/('field-'+str(h))/'trace.npz')
                  and [r['variant']for r in g['rows']]==list(c.configs()),'implementation')
            for r in g['rows']:
                counts[r['variant']].update(n=1,strict=r['qualified'],completed=r['completed'],
                    error=r['unverified_lifts'],late=r['probe_miss']or r['post_miss'],valid=r['numerical_ok'])
            for (a,b,why),z in zip(c.contrasts(),g['comparisons'],strict=True):
                check((z['arm'],z['reference'],z['question'])==(a,b,why),'registration')
                comparisons[a+'-'+b].update(n=1,gain=z['gain'],damage=z['damage'],different=z['first_command']>=0,
                    before_lift=z['before_lift'],before_both=z['before_both'],rescued=z['qualified_rescue'],
                    damaged=z['qualified_damage'])
    return dict(enabled=True,gate=gate0,physical=campaign,missing=missing,
                counts=counts,contrasts=comparisons,fits=len(SEEDS),new_starts=len(seen),formal=False)


def run(out,row,rev):
    phase,*args=row['args']
    if phase=='gate':v=gate()
    elif phase=='fit':v=fit_one(out,*args)
    elif phase=='pack':v=pack(out)
    elif phase=='validation':v=validation()
    elif phase=='rollout':v=panel(out,*args)
    elif phase=='summary':v=summary()
    else:raise ValueError(phase)
    put(out/'data.json',v)
    return dict(status='measured',physical=v.get('physical',0)if phase=='rollout'else 0,
                positions=row['positions'],digest=sha(out/'data.json'))
