"""Cross held physical XDR trajectories with sensor age and combined interference. Shadow only."""
from p05.common import *
from p05 import fit,evaluate as ev
from p05.signals import profiles,ld
from force_data import load_branch,table,sensor_history
import numpy as np,torch,time
from collections import Counter
PIN='2acbe84bb84e8470e325565a7b43501c0dac842b'
NAMES=[c+'-'+a for a in ('ppo_pd9_prep','ppo_student_prep')for c in ('short_brake','hidden_hold')]
SENSORS=('clean','lag6','gap12','mixed5')
def sources(i):
    name=f'P04-dev-XDR-{i:02d}';lease=read(POOL/(name+'.json'))
    d=Path(lease['runtime'])/'work/p04'/name
    check(lease['job']==name and lease['state']=='ended' and lease['exit_code']==0 and
          d.parents[2].name=='MCP-RL-p04-'+PIN[:12] and (d.parent/(name+'.issued')).read_text().strip()==PIN,'XDR identity')
    r=read(d/'result.json');spec=r['spec']['domain']
    check(not r['blocked'] and spec['parent']==i and spec['id']==name and len(r['rows'])+r['unissued']==4,'unresolved XDR')
    for k in NAMES:
        info=dict(parent=f'XDR-{i:02d}',branch=k,tier=spec['tier'],surface=spec['medium'],route=spec['route'],
                  card=k.split('-')[0],source_controller=k.split('-')[1],physical_status=r['status'],
                  source=sha(d/'result.json'),scored=False)
        if k not in r['rows']:
            yield dict(info,reason=r.get('failure_class')or 'unissued'),None,None
            continue
        row=r['rows'][k];info.update(restart=row.get('restart'),still200=row.get('still200'),source_success=row.get('success'))
        if int(row.get('ticks',0) or 0)<=65:
            yield dict(info,reason='short_record'),None,None
            continue
        par=read(d/'parent.json');ph=sha(d/'parent.json')
        m,z=load_branch(d/k,par,ph,row,'stress');m['parent']=info['parent']
        info.update(scored=True,n=m['n'],events=len(m['events']),signal_hash=m['clock'],trajectory=m['trajectory'])
        yield info,m,z

def load(arm,seed):
    if arm in ('free','ordered'):
        check(seed==7651,'LF seed')
        path,r=complete(f'P04-dev-LF-{arm}-7651')
        net,cfg=fit.ref.load_net(path/'weights.pt','cuda')
        check(r['roundtrip'] and r['optimizer_steps']==4096 and cfg['method']==arm,'LF provenance')
    else:
        path,r=complete(PREFIX+fit.tag(arm,seed))
        net,cfg=fit.load(path/'weights.pt')
        check(r['roundtrip'] and cfg==r['config'] and cfg['arm']==arm and cfg['seed']==seed,'X5 provenance')
    check(r['checkpoint']==sha(path/'weights.pt'),'weight binding')
    return net,r['checkpoint']
def calc(out,rev,arm,seed,block):
    start=time.perf_counter();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    net,w=load(arm,seed)
    evidence=[];ledger=[];events=[];points=[];calls=0
    put(out/'start.json',dict(arm=arm,seed=seed,block=block,sensors=SENSORS,weight=w,at=now(),
                              clock='65 previous ticks, original P04 5k labels',closed_loop=False))
    for i in range(24*block,24*block+24):
        for info,m,z in sources(i):
            ledger.append(info)
            if m is None:continue
            classes=ld.labels(m,z);ids=np.arange(65,m['n'])
            for view in SENSORS:
                x,pd,p=profiles(m,z,view)
                calls+=len(ids)
                y,duty,pr,mass=ev.ev.infer(net,x,pd,ids,'cuda')
                evidence.append(dict(parent=m['parent'],branch=m['branch'],domain=view,observation=ev.ev.digest([x,pd]),
                    target=ev.ev.digest([classes]),max_lag=p['max_lag']))
                rows=ev.ev.event_records(m,view,classes,y,duty,pr)
                rows+=ev.extra_reports(m,classes,duty,view)
                # PD9 uses the very same packets, including the last applied control.
                cmd=np.concatenate([x[1:,24:36],x[-1:,24:36]])
                _,_,avg=sensor_history(x[:,:12],x[:,12:24],cmd,x[:,36:])
                a=y.copy();a[:,:,1]=avg
                analytic=[dict(r,rule='pd9')for r in ev.ev.event_records(m,view,classes,a,duty,pr)if r['rule']=='median']
                for r in rows+analytic:
                    if r['rule']in (*ev.RULES,'pd9'):
                        events.append(dict(r,tier=info['tier'],card=info['card'],controller=info['source_controller']))
                points.append(dict(parent=m['parent'],branch=m['branch'],tier=info['tier'],domain=view,count=len(ids),
                    model_mae=float(abs(y[ids,:,1]-z['y'][ids]).mean()),
                    pd9_mae=float(abs(avg[ids]-z['y'][ids]).mean()),
                    brier40=float(np.square(duty[ids,:,0,-1]-(classes[ids,:,0]==21)).mean())))
        put(out/'live.json',dict(step=len(ledger)//4,at=now(),samples=calls,elapsed_s=time.perf_counter()-start))
    check(len(ledger)==96 and len(evidence)==sum(r['scored']for r in ledger)*len(SENSORS),'missing branch')
    for key,v in [('ledger',ledger),('signals',evidence),('events',events),('points',points)]:
        if v:table(out/(key+'.csv'),v)
        else:(out/(key+'.csv')).write_text('')
    summary=[]
    for tier in sorted({x['tier']for x in ledger}):
        for view in SENSORS:
            for rule in (*ev.RULES,'pd9'):
                selected=[r for r in events if r['domain']==view and r['rule']==rule and r['tier']==tier]
                obs=[r for r in selected if not r['censor']and r['truth_ms']is not None]
                summary.append(dict(tier=tier,domain=view,rule=rule,registered=len(selected),positive=len(obs),
                    excluded_or_no_truth=len(selected)-len(obs),strict=sum(t['strict']for t in obs),
                    before=sum(t['reported_before']for t in obs),late=sum(t['late10']for t in obs),miss=sum(t['miss']for t in obs)))
    table(out/'summary.csv',summary)
    return dict(ok=True,arm=arm,seed=seed,block=block,weight=w,planned=96,observed=sum(r['scored']for r in ledger),
                inputs=sha(out/'signals.csv'),physical_source=PIN,samples=calls,seconds=time.perf_counter()-start,
                scope='Offline replay of already generated trajectories. Sensor corruption does not change the controller.')
if __name__=='__main__':
    arm,seed,block=sys.argv[1:]
    run(f'cross-{arm}-{seed}-{block}',calc,arm,int(seed),int(block))
