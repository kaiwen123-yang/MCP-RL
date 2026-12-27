"""P14 E4. Auxiliary proprioceptive sensing, with no material label at inference."""
from .common import *
from . import e4_data as data, e4_fit as fit, w3, j2, s
import itertools, numpy as np
from collections import defaultdict

LABEL='P14E4'
PREFIX='P04-dev-PX14E4-'
D=W/LABEL
PLAN=data.PLAN
REG=PLAN.with_name('e4.json')
CFG=data.CFG
SCOPE=CFG['scope']
GPU=True
END=PREFIX+'summary'
CASES=list(itertools.product(CFG['network'],CFG['seeds']))


def packet(i):return PREFIX+f'packet-{i}'
def model(mode,seed):return PREFIX+f'fit-{mode}-{seed}'


def build():
    rows={}
    for i in w3.IDS:add(rows,packet(i),'report',['packet',i],0,ram=1.5,disk=1)
    fits=[add(rows,model(*args),'fit',['fit',*args],0,[packet(i)for i in w3.IDS],
              gpu=6144,ram=8,disk=1)for args in CASES]
    add(rows,END,'summary',['summary'],0,fits,ram=3,disk=1)
    return rows


def load(write=False):return registry(sys.modules[__name__],write)
def binding():return dict(plan_hash=sha(PLAN),source_trials=sha(w3.REG),upstream=CFG['W3'])
def verify(t):check(t==dict(t,**binding()),'E4 binding')
def await_inputs(t):
    rev=CFG['W3'];root=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'
    a=j2.signed(root,rev,w3.END)
    check(a['acquired']==len(w3.IDS)and not a['missing'] and len(set(w3.IDS))==96,'W3 complete')
def priority(r):return r['args']
def admit(r,active,tasks,rows):
    if r['cost'][2]:return sum(bool(a['cost'][2])for a in active)<2
    return len(active)<int(os.getenv('P14_CPU_WORKERS','4'))


def blocks(subset):
    for i in subset:
        k=packet(i)
        yield W/k/'samples.npz',s.get(k)


def panels():
    for phase,rows in [('diagnostic',w3.DIAG),('transfer',w3.TEST)]:
        yield phase,data.tensors(blocks(rows),'evaluation')


def collect():
    rows=[]
    for mode,seed in CASES:
        k=model(mode,seed);a=s.get(k)
        check(a['seed']==seed and a['mode']==mode and a['digest']==sha(W/k/'model.npz')
              and a['updates']==CFG['updates'] and a['training_parents']==list(w3.TRAIN),'fit')
        check(len(a['reports'])==896,'test panel')
        for r in a['reports']:
            if r['split']=='transfer':
                rows.append(dict(mode=mode,seed=seed,**r))
    stats=[]
    for mode in CFG['network']:
        for variant in ('no_veto','archive'):
            subset=[r for r in rows if r['mode']==mode and r['variant']==variant]
            check(len(subset)==len(w3.TEST)*12*len(CFG['seeds']),'evaluation')
            record=dict(mode=mode,variant=variant,n=len(subset),parents=len(w3.TEST))
            for key in ('load_raw','load_pred','v_raw','v_pred','z_raw','z_pred','brier','load20_rmse','slip80_log_rmse'):
                valid=[float(t[key])for t in subset if t[key] is not None]
                record[key]=float(np.mean(valid)) if valid else None
            stats.append(record)
    return dict(development=True,formal=False,fits=len(CASES),stats=stats,policy_applied=False)


def run(out,row,rev):
    stage,*args=row['args']
    if stage=='packet':obj=data.extract(args[0],out)
    elif stage=='fit':
        training=data.tensors(blocks(w3.TRAIN),args[0])
        obj=fit.learn(out,*args,training,panels())
    else:obj=collect()
    put(out/'data.json',obj)
    return dict(status='measured',positions=0,physical=0,digest=sha(out/'data.json'))
