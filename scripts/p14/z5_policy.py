"""Pack and replay the kernel choices without using closed-loop outcomes."""
from .common import *
from . import b4,b4_table as table,j4_core as c
import numpy as np
import functools

PLAN=ROOT/'experiments/terrain_memory/p14/z5-protocol.json'
CFG=read(PLAN)
UP=BASE/('MCP-RL-p04-'+CFG['B4'][:12])/'work/p04'
LIB=ROOT/'work/onlineZ5/w2_trot.so'
PWIDTH=100*2+101*c.HIDDEN+(c.HIDDEN+1)*3


def get(k):
    from . import j2
    p=read(UP/b4.LABEL/'accepted'/(k+'.json'))
    check(p['result']==sha(UP/k/'result.json')and p['source']==CFG['B4'],'B4 signature')
    return j2.signed(UP,CFG['B4'],k)


def make_features(x):
    x=x.reshape(-1,199).astype('f8')
    m=x.mean(0).astype('f4').astype('f8')
    s=x.std(0).clip(.0002).astype('f4').astype('f8')
    return m,s,np.clip((x-m)/s,-5.,5.)


def lookup(X,U,weights):
    m,sd,x=make_features(X)
    values=np.column_stack([np.where(w['selection'],U,-1.).reshape(-1,6)for w in weights])
    check((values>=0).sum(0).min()>=7,'neighbors')
    return np.ascontiguousarray(np.r_[len(x),len(weights),m,sd,np.column_stack((x,values)).flatten()],dtype='f8')


def make_table(t,weights):
    values=t['U'].mean((0,1))
    packed={'fixed':np.array(np.unravel_index(int(values.argmax()),values.shape))}
    if weights:
        means=[]
        for w in weights:
            p=w['selection']
            means.append(np.where(p,t['U'],0.).sum((0,1))/p.sum((0,1)))
        packed['neighbor_pre']=np.array(np.unravel_index(int(np.mean(means,0).argmax()),values.shape)[:1])
        packed['lookup']=lookup(t['X'],t['U'],weights)
        for k in b4.CFG['methods']:
            for slot,n in [('post',c.STRIDE),('pre',PWIDTH)]:
                v=np.stack([w[slot+'_'+k]for w in weights]).astype('f8')
                check(v.shape==(len(weights),n)and np.isfinite(v).all(),'network dimension')
                packed[slot+'_'+k]=v
    return packed


def pack(out):
    info=get(b4.GATE)
    t=table.unpack(UP/b4.GATE,info,c.TRAIN)
    use=info['summary']['eligible']
    weights=[];proof=[]
    if use:
        for seed in b4.CFG['seeds']:
            k=b4.model(CFG['budget'],seed)
            q=get(k)
            f=UP/k/'actor.npz'
            check(sha(f)==q['files']['actor.npz'] and t['parents'].tolist()==q['training_parents'],'actor hash')
            with np.load(f) as z:w={k:z[k]for k in z.files}
            check(np.array_equal(w['selection'],table.inclusion(t['U'],seed,CFG['budget'])),'sampling')
            weights.append(w);proof.append(sha(f))
    pack=make_table(t,weights);f=out/'policy.npz';np.savez_compressed(f,**pack)
    return dict(enabled=use,version=CFG['B4'],digest=sha(f),models=proof,fixed=pack['fixed'].tolist(),
                training_sources=info['identities'],count=len(t['parents']))


def variants(use):
    # (policy, pre-index or -1 for autonomy, post or -1 for actor, mask, feedback)
    d={'origin':('fixed',0,0,0,0),'grip':('fixed',0,1,0,0),'fixed':('fixed',None,None,0,0)}
    for j in range(3):
        for h in range(2):d[f'rule_{j}_{h}']=('rule',j,-1,h,0)
    d['rule_screen']=('rule',0,-1,0,1)
    d['rule_return']=('rule',0,-1,0,2)
    if use:
        d['knn']=('knn',None,-1,0,0)
        for tag in b4.CFG['methods']:d[tag]=(tag,-1,-1,int(tag=='masked'),0)
        for i in range(3):
            for k in ('multi','masked'):d[k+'_p'+str(i)]=(k,i,-1,int(k=='masked'),0)
        for j,label in ((1,'screen'),(2,'return')):
            d['multi_'+label]=('multi',-1,-1,0,j)
            for method in ('direct','multi'):
                for p in (0,2):d[f'{method}_p{p}_{label}']=(method,p,-1,0,j)
    return d


def parameters(p,setting):
    kind,j,post,mask,mode=setting
    if kind=='fixed' and j is None:j,post=map(int,p['fixed'])
    if kind=='knn':j=int(p['neighbor_pre'][0])
    auto=j==-1
    pre=c.PRE[j] if not auto else -1
    if kind in ('fixed','rule','knn'):
        check(not auto,'rule requires an explicit prior')
        v=c.config(pre,post,bool(mask),mode)
        v[5]=CFG['feedback_penalty']
        v[6]=dict(fixed=0,rule=1,knn=2)[kind]
        if kind=='knn':v=np.r_[v[:8],p['lookup']]
    else:
        v=c.config(0 if auto else pre,post,bool(mask),mode,models=p['post_'+kind],
                   penalty=CFG['feedback_penalty']/CFG['temperature'])
        if auto:
            v[0]=-1
            v=np.r_[v,p['pre_'+kind].flatten()]
    v[7]=CFG['actor_budget_us']
    return np.ascontiguousarray(v,dtype='f8')


def neural(w,x,n):
    d=len(x);h=c.HIDDEN;begin=2*d+d*h
    g=np.clip((x[None]-w[:,:d])/w[:,d:2*d],-5.,5.)
    u=np.tanh(np.einsum('bi,bij->bj',g,w[:,2*d:begin].reshape(-1,d,h))+w[:,begin:begin+h])
    return np.mean(np.einsum('bi,bji->bj',u,w[:,begin+h:-n].reshape(-1,n,h))+w[:,-n:],axis=0)


def nearest(t,x):
    count,seeds=map(int,t[:2])
    z=np.clip((x-t[2:201])/t[201:400],-5.,5.)
    rows=t[400:].reshape(count,-1)
    order=np.argsort(np.sum((rows[:,:199]-z)**2,axis=1),kind='stable')
    s=rows[order,199:].reshape(count,seeds,6)
    return np.array([np.mean([u[u>=0][:7].mean()for u in s[:,:,i].T])for i in range(6)])


def verify_actor(a,record,p,setting):
    kind,j,post,mask,mode=setting
    x=record[:199].copy()
    a.update(probe_us=float(record[268]),probe_miss=bool(record[270]),post_miss=bool(record[271]),feedback=mode,
             probe_proposal=int(record[269]),masked=bool(mask),export_error=0.,winner_parity=True)
    if a['event']<0:return
    if j==-1:
        y=neural(p['pre_'+kind],x[:100],3)
        check(c.PRE[int(y.argmax())]==record[269],'first-stage deployment')
    if a['consumed']<0:return
    if mask:x[100:196]=0.
    if kind=='fixed':
        choice=int(p['fixed'][1]if post is None else post)
        check(a['proposed']==choice,'fixed action')
        check(a['selected']==(0 if record[271] else choice),'fixed delivery')
        return
    if kind=='rule':
        legs=range(4) if mask else [a['watch']]
        risk=any(x[off+4+f]>15 and x[off+39+f]>.12 for off in ([0,48] if mask else [100,148]) for f in legs)
        y=np.array([(.06 if k%2==int(risk)else 0.)-.012*(k>=2)-.006*(k>=4)for k in range(6)])
    elif kind=='knn':y=nearest(p['lookup'],x)
    else:y=neural(p['post_'+kind],x,6)
    err=float(np.max(abs(y-record[256:262])))
    a['export_error']=err
    check(err<1.e-6,'actor comparison')
    if mode:
        risk=record[200:248].reshape(6,8)
        adjusted=table.recover(y/(CFG['temperature']if kind=='rule'else 1.),risk,mode)
        expected=int(adjusted)
    else:expected=int(np.argmax(y))
    a['winner_parity']=bool((0 if record[271] else expected)==a['selected'])
    if not a['winner_parity']:
        check(not mode and abs(y[a['selected']]-y[expected])<=1.e-8,'decision parity')
