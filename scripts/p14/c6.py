"""C6. Independent rule arm, then a conditional extension using the signed U5 models only."""
from .common import *
from . import c6_choice as c,u5,s,j2,w2,w4,g4,h5,l4,e5,j4_core
from collections import defaultdict,Counter
import numpy as np

LABEL='P14C6';PREFIX='P04-dev-PX14C6-';D=W/LABEL;GPU=False
CFG=c.CFG;PLAN=c.PLAN;SCOPE=CFG['scope'];REG=PLAN.with_name('c6.json')
UP=BASE/('MCP-RL-p04-'+CFG['U5'][:12])/'work/p04'
NEW=c.NEW;EXTRA=u5.TEST
RULE=PREFIX+'independent';PACK=PREFIX+'gate';END=PREFIX+'summary'


def job(i):return PREFIX+f'control-{i}'
def build():
    rows={}
    for i in NEW:add(rows,job(i),'control',['rule',i],1+4*len(c.configs(False)),ram=4,disk=2)
    add(rows,RULE,'report',['independent'],0,list(rows),ram=2,disk=1)
    add(rows,PACK,'report',['gate'],0,ram=2,disk=1)
    for i in EXTRA:add(rows,job(i),'control',['learned',i],4*len(c.configs(True)),[PACK],ram=4,disk=2)
    add(rows,END,'summary',['summary'],0,[PACK,RULE],ram=3,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():
    return dict(protocol=sha(PLAN),lib=sha(c.LIB),U5_registry=sha(u5.REG),U5=CFG['U5'],
                M=sha(w2.m_speed.library),veto=j2.binding()['veto'])
def verify(t):check(t==dict(t,**binding()),'C6 binding')
def await_inputs(t):
    b=read(UP/u5.LABEL/'boundary.json')
    check(t['U5']==b['source']and t['U5_registry']==b['registry']and t['M']==b['M']and t['veto']==b['veto'],'U5 owner')
    old=[*h5.IDS,*u5.TRAIN,*u5.VAL,*EXTRA,*w4.IDS,*g4.IDS,*l4.IDS,*e5.IDS,*j4_core.TRAIN,*j4_core.VAL,*j4_core.TEST]
    check(len(NEW)==32 and len(EXTRA)==64 and not set(NEW)&set(old),'split')
    check(len(c.configs(False))==17 and len(c.configs(True))==27,'arms')


def priority(row):
    kind,*args=row['args']
    return (['independent','gate','rule','learned','summary'].index(kind),args)


def ready(k):
    return (UP/u5.LABEL/'accepted'/(k+'.json')).is_file()


def signed(k):
    a=read(UP/u5.LABEL/'accepted'/(k+'.json'))
    check(a['source']==CFG['U5']and a['result']==sha(UP/k/'result.json')and a['lease']==sha(POOL/(k+'.json')),'accepted')
    return j2.signed(UP,CFG['U5'],k)


def before_admission(rows,tasks):
    if tasks[PACK]['stage']=='done'and not s.get(PACK)['enabled']:
        for i in EXTRA:
            r=tasks[job(i)]
            if r['stage']=='new':r.update(stage='not_selected',reason='U5 opportunity gate closed, no frozen model')


def admit(row,active,tasks,rows):
    kind,*args=row['args']
    if kind=='gate':
        if ready(u5.PACK):return True
        state=read(UP/u5.LABEL/'status.json')
        return state['tasks'][u5.PACK]['stage']in ('blocked','error')
    if kind=='summary':return all(tasks[job(i)]['stage'] in ('done','not_selected','blocked','error')for i in EXTRA)
    if kind=='learned':
        if not ready(u5.panel(args[0])):
            state=read(UP/u5.LABEL/'status.json')
            return state['tasks'][u5.panel(args[0])]['stage']in ('blocked','error')and not active
    return len(active)<int(os.getenv('P14_CPU_WORKERS','2'))


def pack():
    x=signed(u5.PACK)
    check(bool(x['enabled'])==bool(signed(u5.GATE)['summary']['eligible']),'trained gate')
    f=UP/u5.PACK/'policy.npz';check(sha(f)==x['digest'],'policy')
    check(len(x['models'])==(5 if x['enabled']else 0),'same ensemble')
    return dict(digest=x['digest'],enabled=x['enabled'],upstream=CFG['U5'],models=x['models'])


def panel(out,i,learned):
    if learned:
        check(i in EXTRA,'delivery')
        p=s.get(PACK);check(p==pack()and p['enabled'],'selected weights')
        with np.load(UP/u5.PACK/'policy.npz')as z:models={k:z[k] for k in z.files}
        source=signed(u5.panel(i))
        if not source['entered']:return dict(parent=i,entered=False,physical=0,groups=[])
        f=UP/u5.panel(i)/'integration.npz'
        check(sha(f)==source['state']and source['phase']=='online','old assignment')
        with np.load(f)as z:start=z['q0'],z['state']
        key=source['state'];n=0
    else:
        from .m_run import fresh
        check(i in NEW,'independent')
        models={}
        start=fresh(out,i)
        if start is None:return dict(parent=i,entered=False,physical=1,groups=[])
        key=sha(out/'integration.npz');n=1
    groups=[]
    for h in range(4):
        dest=out/('field-'+str(h));dest.mkdir()
        put(out/'live.json',dict(at=now(),phase='learned'if learned else'rule',field=h,completed=n,
                                 planned=4*len(c.configs(learned))+int(not learned)))
        test=c.matrix(dest,i,h,start,models,learned)
        if learned:
            ref=source['groups'][h];prior={a['variant']:a for a in ref['rows']}
            check(ref['assignment']==test['assignment']and test['rows'][0]['ctrl_hash']==prior['origin']['ctrl_hash'],'U5 origin')
            for r in test['rows']:
                name=r['variant']
                if name=='origin':old=name
                elif '_old_'in name:old=name.replace('_old_','_')
                elif name.endswith('_raw'):old=name[:-4]
                else:continue
                if old not in prior:continue
                first=prior[old];r['original_arm']=old
                r['old_repeat_same']=first['ctrl_hash']==r['ctrl_hash']
                r['old_timing_miss']=bool(first['probe_miss']or first['post_miss'])
                check(r['old_repeat_same']or r['old_timing_miss']or r['probe_miss']or r['post_miss'],'old repeat')
        groups.append(test);n+=test['physical']
    return dict(parent=i,state=key,learned=learned,groups=groups,entered=True,physical=n)


def aggregate(ids,learned):
    seen=set();missing=[];counts=defaultdict(Counter);paired=defaultdict(Counter)
    for i in ids:
        k=job(i);v=s.get(k)
        if not v['entered']:missing.append(i);continue
        check(v['state']not in seen and v['learned']==learned,'entry')
        seen.add(v['state'])
        for h,t in enumerate(v['groups']):
            check(sha(W/k/('field-'+str(h))/'trace.npz')==t['source'],'controller')
            check(list(c.configs(learned))==[q['variant']for q in t['rows']],'assignment')
            for r in t['rows']:
                counts[r['variant']].update(n=1,strict=r['qualified'],motion=r['success'],complete=r['completed'],
                  probe_timeout=r['probe_miss'],post_timeout=r['post_miss'],invalid=not r['numerical_ok'],
                  restored=r['protected_restore'],more=r['conditional_additions']>0,
                  old_different=r.get('old_repeat_same')is False)
            for r in t['comparisons']:
                paired[r['arm']+'-'+r['reference']].update(n=1,gained=r['gain'],lost=r['damage'],changed=r['changed'],
                  earlier=r['earlier'],same_tick=r['at_lift'],timely_gain=(r['earlier']or r['at_lift'])and r['gain'],
                  earlier_gain=r['earlier']and r['gain'],unmatched=not r['nominal'])
    check(len(seen)+len(missing)==len(ids),'parents')
    return dict(counts=counts,contrasts=paired,missing=missing,parents=len(seen),formal=False)


def run(out,row,rev):
    kind,*args=row['args']
    if kind in ('rule','learned'):obj=panel(out,args[0],kind=='learned')
    elif kind=='gate':obj=pack()
    elif kind=='independent':obj=aggregate(NEW,False)
    elif kind=='summary':
        use=s.get(PACK)['enabled']
        obj=dict(formal=False,enabled=use,independent=s.get(RULE),extension=aggregate(EXTRA,True)if use else None)
    else:raise ValueError(kind)
    put(out/'data.json',obj)
    return dict(status='measured' if obj.get('entered',True)else'no_entry',physical=obj.get('physical',0),
                positions=row['positions'],digest=sha(out/'data.json'))
