"""Pure causal telemetry age sweep. Identical saved trajectories and labels for every model."""
from p06.common import *
from p06 import fusion_eval as ev
from p06.fusion import transfer,load
from p06.timed import ARMS,SEEDS
from force_data import cache_rows,sensor_history,table
import torch,numpy as np,time,gc

LAGS=(1,3,5,7,9,10,11,12)
def delayed(z,lag):
    ix=np.arange(len(z['x']))
    ids=np.maximum(0,ix-lag)
    x=z['x'][ids]
    ctrl=np.concatenate((x[1:,24:36],x[-1:,24:36]))
    a,pd,avg=sensor_history(x[:,:12],x[:,12:24],ctrl,x[:,36:])
    check(np.array_equal(x,a) and np.all(ids<=ix),'changed source')
    clock=np.stack([(ix-ids)/10.,np.r_[0,np.diff(ids)==0]],axis=1).astype('f')
    return np.column_stack((x,clock)),pd,avg,ix-ids
def model(arm,seed):
    if arm=='prior':
        net,h=transfer('plain',seed)
        return net.eval(),h
    d,r=complete(PREFIX+f'fusion-{arm}-{seed}')
    check(r['arm']==arm and r['seed']==seed and r['roundtrip'] and r['checkpoint']==sha(d/'weights.pt'),'predecessor')
    net,cfg=load(d/'weights.pt','cuda')
    check(cfg['arm']==arm and cfg['seed']==seed,'weights')
    return net,r['checkpoint']
def evaluate(out,rev,arm,seed,lag):
    check(seed in SEEDS and ((lag==-1 and arm in (*ARMS,'prior'))or(arm=='native'and lag in LAGS)),'roster')
    torch.set_num_threads(1);torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.monotonic()
    models=list(ARMS) if arm=='native'else [arm]
    delays=[lag]if arm=='native'else LAGS
    cases=[];events=[];roster=[];weights={};calls=0
    for name in models:
        net,h=model(name,seed);weights[name]=h
        sources=ev.all_xdr()if arm=='native'else cache_rows(ev.ld.CACHE,{'stress'})
        for i,r in enumerate(sources):
            if arm=='native':
                info,m,z=r
                if name==models[0]:roster.append(info)
                if m is None:continue
            else:m,z=r
            classes=ev.ld.labels(m,z);ids=np.arange(65,m['n'])
            for delay in delays:
                x,pd,avg,age=delayed(z,delay)
                y,p,g,w=ev.predict(net,x,pd,avg,ids,m['threshold'])
                hits=ev.packet_rules(p,ids,age,avg,m['threshold'])
                tag=f'lag{delay}';calls+=len(ids)
                cases.append(dict(model=name,seed=seed,domain=tag,parent=m['parent'],branch=m['branch'],points=len(ids),
                   mean_abs_N=float(np.abs(y[ids]-z['y'][ids]).mean()),gate_pd9=float(w[ids].mean()),
                   brier=float(((p[ids]-(classes[ids,:,0]==21))**2).mean()),
                   data_hash=ev.ref.digest([x,pd,avg,classes])))
                events.extend(dict(a,model=name,seed=seed)for a in ev.events(m,classes,hits,age,tag))
            if i%4==0:
                elapsed=time.monotonic()-start
                put(out/'live.json',dict(step=len(cases),phase=name,elapsed_s=elapsed,samples_s=calls/elapsed,
                                          at=now(),reserved=torch.cuda.max_memory_reserved()/2**20))
        del net;gc.collect();torch.cuda.empty_cache()
    if arm=='native':
        check(len(roster)==288 and sum(x['scored']for x in roster)==280,'physical denominator')
        table(out/'roster.csv',roster)
        for a in ARMS:
            check([z['data_hash']for z in cases if z['model']==a]==[z['data_hash']for z in cases if z['model']==ARMS[0]],'paired inputs')
    else:check(calls==217574*len(LAGS),'R2 count')
    summary=[]
    for name in models:
        for lag0 in delays:
            tag='lag'+str(lag0)
            for rule in ev.RULES:
                t=ev.count([x for x in events if x['model']==name and x['domain']==tag and x['rule']==rule])
                check(t['positive']==(560 if arm=='native'else 150),'endpoint coverage')
                summary.append(dict(model=name,seed=seed,extra_ms=2*lag0,rule=rule,**t))
    table(out/'cases.csv',cases);table(out/'events.csv',events);table(out/'summary.csv',summary)
    return dict(ok=True,weights=weights,arm=arm,seed=seed,lags=delays,samples=calls,elapsed_s=time.monotonic()-start,
                results=summary,closed_loop=False,new_physics=0)
if __name__=='__main__':
    a,n,t=sys.argv[1:]
    run('delay-'+a+'-'+n+(''if t=='-1'else '-'+t),evaluate,a,int(n),int(t))
