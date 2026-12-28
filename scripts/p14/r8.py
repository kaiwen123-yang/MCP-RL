"""Resume the exact J8 protocol using only unaccepted logical tickets."""
from .common import *
from . import j8 as j,continuation as r,r8_salvage as salvage,r8_mixed
from types import SimpleNamespace
import numpy as np

ledger=r.Ledger('r8')
PREFIX=ledger.prefix
LABEL=ledger.label
REG=ledger.reg
D=ledger.D
PLAN=j.PLAN
END=ledger.key(j.END)
GPU=True
def load(write=False):return ledger.register(j.build(),PLAN,write)
def binding():return dict(j.binding(),ancestry=sha(ledger.H),epoch=ledger.epoch)
def verify(t):check(t==dict(t,**binding()),'R8 seal')
def await_inputs(t):
    j.await_inputs(t);ledger.check()
    check(set(ledger.done)<=set(j.build()),'R8 identities')
def group(row):return j.group(row)
def priority(row):
    action,*args=row['args']
    if action=='tree' and args[0]==16547:return (-2,args)
    if action=='tree' and ledger.previous(row['logical']):return (-1,args)
    return j.priority(row)
def before_admission(rows,tasks):
    j.s=SimpleNamespace(get=ledger.get)
    j.before_admission(j.build(),ledger.shadow(tasks,rows))
def admit(row,active,tasks,rows):
    return j.admit(row,active,ledger.shadow(tasks,rows),rows)

def motion(out,stage,i):
    prior=ledger.previous(j.job(stage,i))
    if stage!='tree' and not prior:return j.motion(out,stage,i)
    model={};learn=False
    if stage in ('online','route'):
        learn=ledger.get(j.PACK)['enabled'];model=j.checked(j.PACK,'policy.npz','weights')
    owned=stage not in ('stress','probe')
    if owned:
        start,n=salvage.entry(out,prior,i,True)
        state=sha(out/'integration.npz')if start is not None else None
    else:
        k=j.job('base',i);src=ledger.get(k);n=0;start=None;state=src.get('state')
        if src['entered']:
            v=j.checked(k,'integration.npz','state');start=v['q0'],v['state']
    if start is None:return dict(parent=i,entered=False,groups=[],physical=n)
    if i in j.plant.VALID or stage in ('online','route'):
        check(state not in ledger.get(j.GATE)['states'],'no train leakage')
    parts=[];new=n
    for h in range(4):
        dst=out/('field-'+str(h));dst.mkdir()
        old=[s/dst.name for s in prior if (s/dst.name).is_dir()]
        if stage=='tree':g=salvage.solve_tree(dst,i,h,start,old)
        elif old:g=r8_mixed.mixed(dst,i,h,start,stage,model,learn,old)
        else:g=j.plant.panel(dst,i,h,start,stage,model,learn)
        new+=g.get('new_full_rollouts',g['physical'])
        parts.append(g)
    return dict(parent=i,entered=True,state=state,groups=parts,learned=learn,
                physical=int(owned)+sum(p['physical'] for p in parts),new_full_rollouts=new,
                retained_entry=bool(owned and not n),reused=sum(p.get('reused',0)for p in parts))

def run(out,row,rev):
    j.s=SimpleNamespace(get=ledger.get)
    j.W=ledger
    stage,*args=row['args']
    if stage in j.PLANSETS:
        v=motion(out,stage,*args)
        f=out/'data.json';put(f,v)
        return dict(status='measured',positions=row['positions'],physical=v['physical'],digest=sha(f))
    return j.run(out,row,rev)
