"""H7. Paired observer interventions on existing H5, U6 and conditional B5 parents."""
from .common import *
from . import h7_driver as d, h5, u6, b5, k7, s, w2, j2
from collections import defaultdict,Counter

PLAN=d.PLAN;CFG=d.CFG;SCOPE=CFG['scope']
REG=PLAN.with_name('h7.json');PREFIX='P04-dev-PX14H7-'
LABEL='P14H7';GPU=False;D=W/LABEL
STRESS=PREFIX+'summary-stress';RULE=PREFIX+'summary-rule';GATE=PREFIX+'learned-gate';END=PREFIX+'summary'


def job(stage,i,g=0):return PREFIX+f'control-{stage}-{i}-{g}'
def ids(stage):
    if stage=='stress':return [(i,g)for i in h5.IDS for g in h5.parts(i)]
    return [(i,0)for i in d.owners[stage].IDS]


def build():
    r={}
    for stage,k in [('stress',STRESS),('rule',RULE)]:
        required=[]
        for i,g in ids(stage):
            required.append(add(r,job(stage,i,g),'control',[stage,i,g],
                           24 if stage=='stress'else 40,ram=3,disk=1))
        add(r,k,'report',['report',stage],0,required,ram=2,disk=1)
    add(r,GATE,'report',['gate'],0,ram=2,disk=1)
    for i,g in ids('learned'):add(r,job('learned',i,g),'control',['learned',i,g],24,[GATE],ram=3,disk=1)
    add(r,END,'summary',['summary'],0,[STRESS,RULE,GATE],ram=2,disk=1)
    return r


def load(write=False):return registry(sys.modules[__name__],write)


def binding():
    return dict(protocol=sha(PLAN),M=sha(w2.m_speed.library),veto=j2.binding()['veto'],
        instant=sha(d.LIB),queued=sha(d.ACTOR),observer=sha(ROOT/'scripts/p14/k7_pair.hpp'),
        k7_protocol=sha(k7.PLAN),registries={m.LABEL:sha(m.REG)for m in [h5,u6,b5,k7]})


def await_inputs(t):
    for m in [h5,u6,b5,k7]:
        b=read(d.root(m)/m.LABEL/'boundary.json')
        check(b['source']==CFG[m.LABEL[3:]] and b['registry']==t['registries'][m.LABEL]and b['M']==t['M'],'donor')
        if m is k7:check(b['observer']==t['observer']and b['protocol']==t['k7_protocol'],'K7 identity')
        else:check(b['veto']==t['veto'],'low-level veto')
    check([len(ids(stage))for stage in ('stress','rule','learned')]==[96,32,32],'all parents')
    check(len(set(h5.IDS)|set(u6.IDS)|set(b5.IDS))==96,'disjoint source populations')
    check(CFG['U5']==b5.CFG['U5']==u6.CFG['U5']and list(h5.CFG['scale'])==[1,.85,1.15],'conditions')
    check(CFG['policy_observers']=={'force_pair':3,'force_dwell':1}and len(CFG['observer'])==4,'methods')
    for use in [True,False]:check(len(d.pairs(use))==2,'pair list')
    check(k7.CFG['treatments']['pair']==3 and k7.CFG['treatments']['dwell']==1,'same observer')


def verify(t):check(t==dict(t,**binding()),'H7 identity')


def before_admission(rows,tasks):
    if tasks[GATE]['stage']=='done'and not s.get(GATE)['enabled']:
        for i,g in ids('learned'):
            r=tasks[job('learned',i,g)]
            if r['stage']=='new':r.update(stage='not_selected',reason='no learned B5 controller')


def priority(r):
    stage,*args=r['args']
    if stage in ['report','gate','summary']:return (0,stage,args)
    idx=args[0]-d.owners[stage].IDS.start
    # Interleave immediately available parents from the independent donor streams.
    return (1,idx,['rule','stress','learned'].index(stage),args)


def admit(row,active,tasks,rows):
    stage,*args=row['args']
    if stage=='gate':return d.received(b5,b5.GATE)
    if stage=='summary':return all(tasks[job('learned',i,g)]['stage']in
        ('done','not_selected','blocked','error')for i,g in ids('learned'))
    if stage=='report':return True
    if len(active)>=int(os.getenv('P14_CPU_WORKERS','2')):return False
    if stage=='stress':return d.received(h5,h5.job(*args))
    if stage=='learned':return d.received(b5,b5.job(args[0]))and d.received(b5,b5.PACK)
    return d.received(u6,u6.job(args[0]))


def records(obj,stage):
    if stage=='stress':yield from obj['rows']
    else:
        for g in obj['groups']:yield from g['rows']


def report(stage):
    seen={};missing=set();counts=defaultdict(Counter)
    all_rows=0;expected=40 if stage=='rule'else 24
    for i,g in ids(stage):
        k=job(stage,i,g);a=s.get(k)
        if not a['entered']:missing.add(i);continue
        check(a['parent']==i and a['state']==seen.setdefault(i,a['state']),'paired source')
        seq=list(records(a,stage))
        check(len(seq)==a['physical']==expected,'unmodified denominator')
        all_rows+=len(seq)
        for r in seq:
            label=r['clock']if stage=='stress'else r['variant']
            counts[label+'/'+r['method']].update(n=1,strict=r['qualified'],complete=r['completed'],gain=r['gain'],
              hurt=r['harm'],changed=r['shifted'],updated=r['first_update']is not None,numerical_error=not r['numerical_ok'],
              large=r['above1'],reused=r['reused_motion']is not None)
    check(len(set(seen.values()))==len(seen) and not missing.intersection(seen)and len(seen)+len(missing)==32,'starts')
    return dict(phase=stage,counts=counts,actual=all_rows,entered=len(seen),missing=sorted(missing),formal=False)


def run(out,row,rev):
    stage,*args=row['args']
    if stage=='gate':
        v=d.signed(b5,b5.GATE)
        q=dict(enabled=v['enabled'],source=v['from_sha256'],upstream=CFG['B5'])
    elif stage=='summary':
        enabled=s.get(GATE)['enabled']
        q=dict(stress=s.get(STRESS),rule=s.get(RULE),learned=report('learned')if enabled else None,formal=False)
    elif stage=='report':q=report(args[0])
    elif stage=='stress':q=d.stress(out,*args)
    elif stage in ('rule','learned'):q=d.online(out,args[0],stage=='learned')
    else:raise ValueError(stage)
    put(out/'data.json',q)
    return dict(positions=row['positions'],physical=q.get('physical',0),status='observed'if q.get('entered',True)else 'no_entry',
                digest=sha(out/'data.json'))
