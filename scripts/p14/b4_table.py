"""Assemble J4 rows by parent from signed paths. No validation data enter training."""
from .common import *
from . import j4,j2,j4_core
import hashlib,numpy as np
from pathlib import Path

PLAN=ROOT/'experiments/terrain_memory/p14/b4-protocol.json'
CFG=read(PLAN)
REV=CFG['J4']
UP=BASE/('MCP-RL-p04-'+REV[:12])/'work/p04'
DATES=UP/j4.LABEL


def signed(k):
    who=read(DATES/'accepted'/(k+'.json'))
    check(who['source']==REV and who['result']==sha(UP/k/'result.json') and
          who['lease']==sha(POOL/(k+'.json')),'accepted identity')
    return j2.signed(UP,REV,k)


def read_tree(i,h):
    k=j4.job(i,h)
    doc=signed(k);file=UP/k/'event.npz'
    check(doc['assignment']==j4_core.scene(i)[0] and doc['physical']==18 and
          doc['digest']==sha(file) and doc['field']==h and doc['parent']==i,'tree')
    with np.load(file) as d:
        x,y,v,u,legal=(d[n]for n in ['features','consequences','feedback','utility','legal'])
    check(x.shape==(3,199)and y.shape==(3,6,3,10)and v.shape==(3,6,8)and u.shape==(3,6),'dimensions')
    check(np.array_equal(x[:,:100],np.broadcast_to(x[0,:100],(3,100))),'probe prefix')
    check(all(np.isfinite(z).all()for z in (x,y,v,u)),'finite')
    rows=doc['rows'];more=[]
    check(len({q['before_packet']for q in rows})==1,'causal identity')
    for a in range(3):
        branch=rows[a*6:(a+1)*6]
        check(len({r['before_decision']for r in branch})==1,'continuation prefix')
        for b,r in enumerate(branch):
            check(r['pre']==j4_core.PRE[a] and r['assigned_post']==b and r['actor_hash']==j4_core.hash_array(x[a])
                  and (r['consumed']>=0)==legal[a] and r['utility']==u[a,b],'row identity')
            check(r['qualified']==(u[a,b]>0)and u[a,b]<=1.,'strict')
            more.append([r['qualified'],r['completed'],r['slip_m'],r['rmse'],r['work_J'],r['unverified_lifts'],
                       r['max_yield_m'],r['projection_fraction'],r['on_time'],r['numerical_ok']])
        if not legal[a]:check(np.ptp(u[a])==0,'void action changed return')
    return rows,(x,y,v,u,legal,np.array(more).reshape(3,6,-1))


def collect(ids,out):
    source=[];blocks=[];rows=[];missing=[]
    for i in ids:
        a=signed(j4.entry(i))
        if not a['entered']:
            missing.append(i)
            continue
        source.append([i,a['state']])
        for h in range(4):
            item,arrays=read_tree(i,h)
            rows.extend(item);blocks.append(arrays)
    check(len(set(r[1] for r in source))==len(source),'identical start')
    file=out/'matrix.npz'
    if blocks:
        arrays={k:np.stack(v).reshape(len(source),4,*v[0].shape) for k,v in zip('XYVULR',zip(*blocks))}
        np.savez_compressed(file,parents=np.array([r[0]for r in source]),**arrays)
    return dict(summary=j4.review(rows),identities=source,missing=missing,source_commit=REV,
                rows=len(rows),sha256=sha(file)if blocks else None)


def unpack(path,info,ids):
    file=path/'matrix.npz'
    check(info['source_commit']==REV and info['sha256']==sha(file),'source digest')
    with np.load(file)as z:t={k:z[k]for k in z.files}
    check(set(t['parents'])<=set(ids) and len(set(t['parents']))==len(t['parents']),'split')
    return t


def inclusion(U,seed,k):
    check(0<k<=U.shape[-1]==6,'design')
    a=np.random.default_rng(seed).random(U.shape).argsort(axis=-1).argsort(axis=-1)
    return a<k


def adjusted(pred,U,mask):
    k=mask.sum(-1,keepdims=True)
    check(k.min()>0,'positive probability')
    return np.where(k==6,U,pred+6./k*np.where(mask,U-pred,0.))


def available(t,masked):
    x=t['X'].astype('f4').copy()
    if masked:x[...,100:196]=0
    return x


def recover(values,feedback,method):
    if not method:return values.argmax(-1)
    ok=feedback[...,6]>.5
    score=CFG['temperature']*values-(CFG['penalty']*feedback[...,7] if method==2 else 0.)
    return np.where(ok.any(-1),np.where(ok,score,-1.e30).argmax(-1),0)


def choose(t,p,b):
    n=len(t['parents'])
    s=np.arange(n)[:,None];g=np.arange(4)[None,:]
    p=np.broadcast_to(p,(n,4))
    a=np.broadcast_to(b,(n,4))
    return t['U'][s,g,p,a],t['R'][s,g,p,a]
