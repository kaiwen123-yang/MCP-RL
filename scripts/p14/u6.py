"""Independent queued-clock study. An optional transfer stage only uses the original U5 gate."""
from .common import *
from . import c6,u5,s,j2,w2,w4,g4,h5,l4,e5,j4_core,u6_control as c
from collections import defaultdict, Counter
import numpy as np

LABEL='P14U6'
PREFIX='P04-dev-PX14U6-'
D=W/LABEL
GPU=False
CFG=c.CFG
PLAN=c.PLAN
SCOPE=CFG['scope']
REG=PLAN.with_name('u6.json')
IDS=c.PARENTS
RULE=PREFIX+'independent'
PACK=PREFIX+'gate'
END=PREFIX+'summary'


def job(i,use=False):
    return PREFIX+('transfer-' if use else 'control-')+str(i)


def build():
    rows={}
    initial=1+4*len(c.configs(False))
    for i in IDS:add(rows,job(i),'control',['rule',i],initial,ram=4,disk=2)
    add(rows,RULE,'report',['independent'],0,list(rows),ram=2,disk=1)
    add(rows,PACK,'report',['gate'],0,ram=2,disk=1)
    for i in IDS:add(rows,job(i,True),'control',['transfer',i],4*len(c.configs(True)),[PACK,job(i)],ram=4,disk=2)
    add(rows,END,'summary',['summary'],0,[PACK,RULE],ram=3,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)


def binding():
    return dict(protocol=sha(PLAN),lib=sha(c.LIB),M=sha(w2.m_speed.library),veto=j2.binding()['veto'],
                U5=CFG['U5'],U5_registry=sha(u5.REG),prior={n:sha(m.REG)for n,m in
                 [('L4',l4),('C6',c6),('H5',h5)]})


def verify(t):check(t==dict(t,**binding()),'U6 binding')


def await_inputs(t):
    check(c6.CFG['U5']==CFG['U5'] and c6.UP.name=='p04','U5 dependency')
    for lane in ['U5','C6','H5','L4']:
        rev=CFG[lane]
        b=read(BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'/('P14'+lane)/'boundary.json')
        reg=t['U5_registry']if lane=='U5'else t['prior'][lane]
        check(rev==b['source']and b['registry']==reg and b['M']==t['M']and b['veto']==t['veto'],'predecessor')
    old=[*h5.IDS,*u5.TRAIN,*u5.VAL,*u5.TEST,*w4.IDS,*g4.IDS,*l4.IDS,*e5.IDS,
         *j4_core.TRAIN,*j4_core.VAL,*j4_core.TEST,*w2.IDS,*c6.NEW]
    check(len(IDS)==32 and not set(IDS).intersection(old),'disjoint starts')
    check(len(c.configs(False))==22 and len(c.configs(True))==34 and c.PRIMARY==('planned','force_only'),'arms')
    for use in [False,True]:
        table=c.configs(use);pairs=list(c.contrasts(use))
        check(len(set(pairs))==len(pairs)and all(a in table and b in table and a!=b for a,b,_ in pairs),'contrasts')


def priority(r):
    k,*args=r['args']
    return (['independent','gate','rule','transfer','summary'].index(k),args)


def before_admission(rows,tasks):
    if tasks[PACK]['stage']=='done'and not s.get(PACK)['enabled']:
        for i in IDS:
            q=tasks[job(i,True)]
            if q['stage']=='new':q.update(stage='not_selected',reason='U5 training opportunity gate closed')


def admit(row,active,tasks,rows):
    kind=row['args'][0]
    if kind=='gate':
        if c6.ready(u5.PACK):return True
        state=read(c6.UP/u5.LABEL/'status.json')
        return state['tasks'][u5.PACK]['stage']in ('blocked','error')
    if kind=='summary':return all(tasks[job(i,True)]['stage'] in ('done','not_selected','blocked','error')for i in IDS)
    return len(active)<int(os.getenv('P14_CPU_WORKERS','2'))


def pack():
    item=c6.pack()
    check(item['upstream']==CFG['U5'],'transfer source')
    return item


def check_transfer(key,a):
    check(a['enabled'] and a['source']==CFG['U5'] and 'excluded_states'in a,'U5 export')
    check(key not in a['excluded_states'] and len(a['excluded_states'])==len(set(a['excluded_states'])),'development split')


def panel(out,i,use):
    if use:
        info=s.get(PACK)
        check(info==pack()and info['enabled'],'actor eligibility')
        with np.load(c6.UP/u5.PACK/'policy.npz')as f:models={k:f[k]for k in f.files}
        a=s.get(job(i))
        if not a['entered']:return dict(parent=i,entered=False,physical=0,groups=[])
        f=W/job(i)/'integration.npz';key=sha(f)
        check(a['state']==key,'same state')
        check_transfer(key,c6.signed(u5.PACK))
        with np.load(f)as z:start=z['q0'],z['state']
        n=0
    else:
        from .m_run import fresh
        models={};start=fresh(out,i)
        if start is None:return dict(parent=i,entered=False,physical=1,groups=[])
        n=1;key=sha(out/'integration.npz')
    groups=[]
    for h in range(CFG['worlds']):
        area=out/('field-'+str(h));area.mkdir()
        put(out/'live.json',dict(at=now(),phase='transfer'if use else'rule',field=h,completed=n,
                                 planned=4*len(c.configs(use))+int(not use)))
        one=c.matrix(area,i,h,start,models,use)
        if use:
            first=a['groups'][h]
            r=first['rows'][0]
            check(first['assignment']==one['assignment'] and r['variant']=='origin','original trajectory')
            for b in one['rows']:
                check(r['input_sha']==b['input_sha'] and r['force_signal']==b['force_signal'],'same experiment')
                if (b['clock'],b['sensor'])==c.PRIMARY:
                    check(r['before_packet']==b['before_packet']and r['event']==b['event'],'same start of probe')
        groups.append(one);n+=one['physical']
    return dict(parent=i,entered=True,state=key,physical=n,groups=groups)


def aggregate(use):
    seen=set();missing=[];count=defaultdict(Counter);effects=defaultdict(Counter)
    for i in IDS:
        a=s.get(job(i,use))
        if not a['entered']:missing.append(i);continue
        check(a['state']not in seen,'identities')
        seen.add(a['state'])
        check(len(a['groups'])==4,'worlds')
        for h,one in enumerate(a['groups']):
            check([r['variant']for r in one['rows']]==list(c.configs(use))and
                  one['assignment']==c.scene(i)[0]and one['source']==sha(W/job(i,use)/('field-'+str(h))/'trace.npz'),
                  'delivery')
            for r in one['rows']:
                count[r['variant']].update(n=1,strict=r['qualified'],completed=r['completed'],
                    invalid=not r['numerical_ok'],missed=r['probe_miss']or r['post_miss'],
                    eligible=r['consumed']>=0,on_time=r['policy_time_ok'],prior_load=r['before_physical_loss'],
                    release_errors=r['unverified_lifts'])
            for r,(key,ref,why)in zip(one['comparisons'],c.contrasts(use),strict=True):
                check((r['arm'],r['reference'],r['question'])==(key,ref,why),'comparison')
                effects[key+'-'+ref].update(n=1,changed=r['first_command']>=0,gained=r['gain'],lost=r['damage'],
                    early=r['before_lift'],before_both=r['before_both'],qual_gain=r['qualified_rescue'],
                    qual_loss=r['qualified_damage'],missed=r['miss'])
    return dict(counts=count,contrasts=effects,missing=missing,parents=len(seen),formal=False)


def run(out,row,rev):
    kind,*args=row['args']
    if kind in ('rule','transfer'):obj=panel(out,args[0],kind=='transfer')
    elif kind=='gate':obj=pack()
    elif kind=='independent':obj=aggregate(False)
    elif kind=='summary':
        use=s.get(PACK)['enabled']
        obj=dict(formal=False,enabled=use,independent=s.get(RULE),extension=aggregate(True)if use else None)
    else:raise ValueError(kind)
    put(out/'data.json',obj)
    return dict(status='compared'if obj.get('entered',True)else'no_entry',
                positions=row['positions'],physical=obj.get('physical',0),digest=sha(out/'data.json'))
