"""B4 launches when the registered J4 training parents have been signed.
Diagnostic fits retain their decisions. They never own a simulator or change a frozen actor.
"""
from .common import *
from . import j4, s, b4_table as data, b4_eval as ev
import itertools

LABEL='P14B4'
PREFIX='P04-dev-PX14B4-'
D=W/LABEL
PLAN=data.PLAN
REG=PLAN.with_name('b4.json')
CFG=data.CFG
SCOPE=CFG['scope']
GATE=PREFIX+'gate'
OUTER=PREFIX+'outer'
END=PREFIX+'summary'
GPU=True
PAIRS=list(itertools.product(CFG['budgets'],CFG['seeds']))


def model(budget,seed):return PREFIX+f'fit-{budget}-{seed}'
def evaluate(budget,seed):return PREFIX+f'eval-{budget}-{seed}'


def build():
    rows={}
    add(rows,GATE,'report',['train'],0,ram=3,disk=1)
    add(rows,OUTER,'report',['validation'],0,[GATE],ram=3,disk=1)
    for b,a in PAIRS:
        add(rows,model(b,a),'fit',['fit',b,a],0,[GATE],ram=5,gpu=6144,disk=1)
        add(rows,evaluate(b,a),'report',['evaluate',b,a],0,[GATE,OUTER,model(b,a)],ram=4,disk=1)
    add(rows,END,'summary',['summary'],0,[GATE,OUTER],ram=2,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(plan_hash=sha(PLAN),source_tree=sha(j4.REG),upstream=CFG['J4'])
def verify(t):check(t==dict(t,**binding()),'B4 binding')


def await_inputs(t):
    b=read(data.DATES/'boundary.json')
    check(t['source_tree']==b['registry'] and b['source']==data.REV,'tree version')


def prior(ids):
    return [k for i in ids for k in [j4.entry(i),*[j4.job(i,h)for h in range(4)]]]


def opened(ids):
    p=read(data.DATES/'status.json')
    check(p['source']==data.REV,'tree owner')
    ready={p['tasks'][k]['stage'] for k in prior(ids)}
    return ready=={'done'} or bool(ready & {'error','blocked'})


def priority(r):
    mode,*a=r['args']
    return (['train','validation','fit','evaluate','summary'].index(mode),a)


def before_admission(rows,tasks):
    if tasks[GATE]['stage']=='done'and not s.get(GATE)['summary']['eligible']:
        for b,z in PAIRS:
            for k in (model(b,z),evaluate(b,z)):
                if tasks[k]['stage']=='new':tasks[k].update(stage='not_selected',reason='J4 training opportunity did not qualify')


def admit(r,active,tasks,rows):
    stage=r['args'][0]
    if stage=='train':return opened(j4.TRAIN)
    if stage=='validation':return opened(j4.VAL)
    if stage=='summary':return all(tasks[evaluate(*p)]['stage'] in ('done','not_selected','error','blocked')for p in PAIRS)
    return len(active)<4 and (stage!='fit' or sum(a['cost'][2]>0 for a in active)<2)


def table(stage):
    return data.unpack(W/stage,s.get(stage),j4.TRAIN if stage==GATE else j4.VAL)


def report():
    a=s.get(GATE);b=s.get(OUTER)
    result=dict(training=a['summary'],validation=b['summary'],train=a['summary']['eligible'],
                formal=False,physical_delivery=False,fits=0)
    if not result['train']:return result
    for k in CFG['budgets']:
        tests=[s.get(evaluate(k,seed)) for seed in CFG['seeds']]
        check(all(t['parents']==tests[0]['parents'] for t in tests),'paired parents')
        result['budget_'+str(k)]=ev.paired(tests)
        result['fits']+=len(tests)
    return result


def run(out,row,rev):
    stage,*args=row['args']
    if stage=='train':obj=data.collect(j4.TRAIN,out)
    elif stage=='validation':
        obj=data.collect(j4.VAL,out)
        sign=s.get(GATE)
        check(not set(r[1]for r in sign['identities'])&set(r[1]for r in obj['identities']),'state overlap')
    elif stage=='fit':
        from . import b4_learn as learn
        obj=learn.train(out,table(GATE),*args)
    elif stage=='evaluate':
        k=model(*args)
        obj=ev.assess(table(GATE),table(OUTER),out,W/k,s.get(k))
    else:obj=report()
    put(out/'data.json',obj)
    return dict(status='measured',positions=0,physical=0,digest=sha(out/'data.json'))
