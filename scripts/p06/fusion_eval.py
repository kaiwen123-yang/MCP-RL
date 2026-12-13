"""One fixed readout after each trained model. Keep absolute time and nominal timestamps separate."""
from p06.common import *
from p06 import fusion
from p06.timed import stream,TEST,batch
from p05 import cross
from force_data import cache_rows,table,save
import large_eval as ref,large_data as ld
import numpy as np,torch,time
from collections import defaultdict
RULES=('raw50','persist6','adaptive','pd9')
CROSS=('clean','lag6','gap12','mixed5')
def packet_rules(p,ids,age,avg,threshold):
    # Support probability available at k uses states through k-1 and commands through k-2.
    out=np.zeros((len(age),2,len(RULES)),bool)
    low=p>=.5
    out[:,:,0]=low
    ok=low.copy()
    eligible=low.copy()
    extra=np.maximum(0,3-age[ids-1])
    for delay in range(1,4):
        ok[ids]&=low[ids-delay]
        eligible[ids]&=low[ids-delay]|(extra<delay)[:,None]
    out[:,:,1]=ok;out[:,:,2]=eligible
    high=(avg>=threshold)
    stable=np.lib.stride_tricks.sliding_window_view(high,21,axis=0).all(-1)
    out[20:,:,3]=stable[:,[0,1]]&stable[:,[3,2]]
    return out
@torch.inference_mode()
def predict(net,x,pd,avg,ids,th,device='cuda'):
    d={k:torch.as_tensor(a,device=device)for k,a in (('x',x),('pd',pd),('avg',avg))}
    y=np.full((len(x),4),np.nan,'f');p=np.full((len(x),2),np.nan,'f')
    w=np.full_like(y,np.nan);u=np.full_like(p,np.nan)
    for j in range(0,len(ids),384):
        take=ids[j:j+384];v=torch.as_tensor(take,device=device)
        vals=net.estimate(*batch(d,v),torch.full((len(take),),th,device=device))
        for a,b in zip((y,p,w,u),(vals[0][:,:,1],*vals[3:])):a[take]=b.cpu().numpy()
    check(all(np.isfinite(v[ids]).all()for v in (y,p,w,u)),'missing values')
    return y,p,w,u
def events(m,classes,passed,age,tag):
    for evt in m['events']:
        i=ref.which(evt['pair']);start=max(evt['lift'],65)+20;end=min(m['n'],evt['end'])
        true=evt['truth_ms'];reason=ref.ev.common.censor(m,evt)
        for idx,name in enumerate(RULES):
            ids=np.arange(start,end)
            if name=='persist6':ids=ids[3:]
            if name=='adaptive':ids=ids[ids>=start+np.maximum(0,3-age[ids-1])]
            hits=ids[passed[ids,i,idx]]
            k=int(hits[0])if len(hits)else None
            at=None if k is None else (k-m['release'])*2
            diff=None if k is None or reason or true is None else at-true
            yes=bool(k is not None and classes[k,i,0]==21)
            yield dict(domain=tag,parent=m['parent'],branch=m['branch'],ordinal=evt['ordinal'],rule=name,censor=reason,
                truth_ms=true,actual_ms=at,err=diff,verified=bool(diff is not None and -1.e-7<=diff<=10.+1.e-7 and yes),
                raw_gap=bool(k is not None and not yes),before=bool(diff is not None and diff< -1.e-7),
                late=bool(diff is not None and diff>10+1.e-7),miss=bool(not reason and k is None and true is not None),
                extra_age_ms=None if k is None else int(age[k-1])*2)
def count(rows):
    positive=[r for r in rows if not r['censor'] and r['truth_ms']is not None]
    return dict(n=len(rows),positive=len(positive),excluded=len(rows)-len(positive),
                **{k:sum(r[k]for r in positive)for k in ('verified','raw_gap','before','late','miss')})
def all_xdr():
    for i in range(72):
        yield from cross.sources(i)
def score(out,rev,arm,seed,mode):
    torch.set_num_threads(1);torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    src,r=complete(PREFIX+f'fusion-{arm}-{seed}');model=src/'weights.pt'
    check(sha(model)==r['checkpoint'] and r['roundtrip'],'weight binding')
    net,cfg=fusion.load(model,'cuda')
    check(json.loads(json.dumps(cfg))==r['config'] and (cfg['arm'],cfg['seed'])==(arm,seed),'model binding')
    groups=(('R2',cache_rows(ld.CACHE,{'stress'})),('P1',ref.p1.iter_sources()))if mode=='sense' else (('XDR',all_xdr()),)
    roster=[];points=[];occurrences=[];tests=[];keys=[];t0=time.perf_counter();calls=0
    for split,g in groups:
        for ix,entry in enumerate(g):
            if split=='XDR':
                info,m,z=entry;roster.append(info)
                if m is None:continue
            else:m,z=entry[:2]
            ids=entry[-1]if split=='P1'else np.arange(65,m['n'])
            classes=ld.labels(m,z)
            for tag in (CROSS if mode=='cross'else TEST):
                x,pd,avg,age=stream(m,z,tag)
                y,p,w,u=predict(net,x,pd,avg,ids,m['threshold'])
                passed=packet_rules(p,ids,age,avg,m['threshold']);calls+=len(ids)
                key=dict(split=split,domain=tag,parent=m['parent'],branch=m['branch'])
                keys.append(dict(key,sha=ref.digest([x,pd,avg,classes]),max_lag=int(age.max())))
                if split=='P1':
                    for pr in entry[2]:
                        k=pr['k'];j=ref.which([int(v)for v in pr['pair'].split('+')])
                        check(np.isfinite(p[k-3:k+1,j]).all(),'gap in challenge')
                        for l,name in enumerate(RULES):
                            tests.append(dict(key,k=k,rule=name,probe=pr['probe'],pair=j,label=bool(pr['label']),
                                passed=bool(passed[k,j,l]),hash=pr['window_sha']))
                else:
                    occurrences.extend(dict(v,split=split)for v in events(m,classes,passed,age,tag))
                    points.append(dict(key,n=len(ids),force=float(np.abs(y[ids]-z['y'][ids]).mean()),
                        brier=float(((p[ids]-(classes[ids,:,0]==21))**2).mean()),
                        gate_force=float(w[ids].mean()),gate_event=float(u[ids].mean())))
            put(out/'live.json',dict(step=ix+1,phase=split,at=now(),samples_s=calls/(time.perf_counter()-t0),elapsed_s=time.perf_counter()-t0))
    if mode=='cross':
        check(len(roster)==288 and sum(t['scored']for t in roster)==280 and len(keys)==1120,'XDR coverage')
    else:check(len(keys)==152*len(TEST),'test coverage')
    result=[]
    for tag in (CROSS if mode=='cross'else TEST):
        selected=[v for v in points if v['domain']==tag]
        parents=set(t['parent']for t in selected)
        def mean(k):
            a=[]
            for parent in parents:
                b=[v for v in selected if v['parent']==parent]
                a.append(sum(v[k]*v['n']for v in b)/sum(v['n']for v in b))
            return float(np.mean(a))
        overall={k:mean(k)for k in ('force','brier','gate_force','gate_event')}
        for name in RULES:
            total=count([v for v in occurrences if v['domain']==tag and v['rule']==name])
            check(total['positive']==(150 if mode=='sense'else 560),'identity count')
            difficult=ref.challenge([r for r in tests if r['domain']==tag and r['rule']==name])if tests else {}
            result.append(dict(domain=tag,rule=name,**overall,**total,**difficult))
    for file,rows in (('events',occurrences),('probes',tests),('inputs',keys),('signals',points),('roster',roster),('summary',result)):
        if rows:table(out/(file+'.csv'),rows)
    return dict(ok=True,arm=arm,seed=seed,mode=mode,checkpoint=r['checkpoint'],inputs=sha(out/'inputs.csv'),
                samples=calls,elapsed_s=time.perf_counter()-t0,results=result,new_physics=0,control=False)
if __name__=='__main__':
    a,n,m=sys.argv[1:]
    run(f'{m}-{a}-{n}',score,a,int(n),m)
