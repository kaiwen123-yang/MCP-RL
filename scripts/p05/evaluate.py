"""Fixed readout for the 2x2, 3-seed panel. No change in thresholds per sensor view."""
from p05.common import *
from p05.signals import PANEL,profiles,ld,cache_rows
from p05 import fit
from force_data import save,table
import large_eval as ev
import numpy as np,torch,time
from collections import defaultdict
RULES=('pair50','pair90','median','lower_q10','delay6','persist6')
def extra_reports(m,classes,duty,tag):
    extra=[]
    for e in m['events']:
        i=ev.which(e['pair']);lo=max(65,e['lift'])+20;end=e['end'];t=m['release']
        cens=ev.ev.common.censor(m,e);truth=e['truth_ms']
        hit=duty[lo:end,i,0,-1]>=.5
        for rule in ('delay6','persist6'):
            ids=np.flatnonzero(hit)
            first=None if not len(ids) else int(ids[0])+3
            if rule=='persist6':first=ev.ev.common.first_run(hit,4)
            k=None if first is None or lo+first>=end else int(lo+first)
            at=None if k is None else 2*(k-t)
            err=None if cens or k is None or truth is None else at-truth
            label=bool(k is not None and classes[k,i,0]==21)
            ok=bool(err is not None and abs(err)<=10+1e-7)
            extra.append(dict(parent=m['parent'],branch=m['branch'],domain=tag,ordinal=e['ordinal'],
                rule=rule,censor=cens,truth_ms=truth,detected_ms=at,error_ms=err,match10=ok,
                strict=ok and err>=-1e-7 and label,reported_before=bool(err is not None and err< -1e-7),
                not_sustained=bool(k is not None and not label),early10=bool(err is not None and err< -10),
                late10=bool(err is not None and err>10),miss=bool(truth is not None and not cens and k is None)))
    return extra
def scores(m,truth,y,duty,projected,tag):
    depths={}
    with np.load(Path(m['source'])/'signals.npz',allow_pickle=False)as z:raw=z['raw_fz']
    for r in truth:
        k=r['k'];pair=list(map(int,r['pair'].split('+')))
        v=raw[10*k-201:10*k,pair]
        check(hashlib.sha256(v.tobytes()).hexdigest()==r['window_sha'],'target identity')
        depths[r['window_sha']]=float(v.min())/r['threshold_N']
    for row in ev.probes(m,truth,y,duty,projected,tag):
        if row['rule']not in RULES:continue
        row['min_relative']=depths[row['target_sha']]
        yield row
        if row['rule']=='pair50':
            k=row['k'];i=ev.which(list(map(int,row['pair'].split('+'))))
            p=duty[k-3:k+1,i,0,-1]
            check(len(p)==4 and np.isfinite(p).all(),'unavailable previous scores')
            yield dict(row,rule='delay6',passed=bool(p[0]>=.5))
            yield dict(row,rule='persist6',passed=bool((p>=.5).all()))
def summarize(points,events,tests):
    tagrows=defaultdict(list);proberows=defaultdict(list)
    for a in events:tagrows[(a['domain'],a['rule'])].append(a)
    for a in tests:proberows[(a['domain'],a['rule'])].append(a)
    result={}
    for view,r in PANEL:
        tag=ev.tag(view,r)
        rows=[a for a in points if a['domain']==tag]
        check(len(rows)==88,'R2 roster')
        result[tag]=dict(pressure=ev.macro(rows,ev.POINTS),rules={})
        for name in RULES:
            es=tagrows[tag,name];ps=proberows[tag,name]
            check(len(es)==153 and len(ps)==414,'roster')
            deep=[t for t in ps if t['probe']=='hard_negative' and t['min_relative']<.90]
            check(len(deep)==31,'deep negative strata')
            result[tag]['rules'][name]=dict(**ev.summary(es),**ev.challenge(ps),deep_fp=sum(int(t['passed'])for t in deep))
    return result
def run_eval(out,rev,arm,seed):
    path,r=complete(PREFIX+fit.tag(arm,seed));file=path/'weights.pt'
    check(sha(file)==r['checkpoint']and r['steps']==4096 and r['roundtrip'],'checkpoint integrity')
    net,cfg=fit.load(file)
    check(cfg==r['config'] and cfg['seed']==seed and cfg['arm']==arm and cfg['fit_sha']==sha(HERE/'fit.py') and
          cfg['input_sha']==sha(HERE/'signals.py'),'model binding')
    torch.set_num_threads(1);torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.perf_counter()
    put(out/'start.json',dict(id=out.name,at=now(),source=rev,checkpoint=r['checkpoint'],arm=arm,seed=seed,panel=PANEL,
        inputs=cfg['input_sha'],scorer=sha(__file__),precision='FP32',closed_loop=False))
    points=[];events=[];tests=[];evidence=[];count=0
    for split,g in [('R2',cache_rows(ld.CACHE,{'stress'})),('P1',ev.p1.iter_sources())]:
        for j,entry in enumerate(g):
            m,z=entry[:2];classes=ld.labels(m,z)
            ids=np.arange(65,m['n']) if split=='R2' else entry[-1]
            for view,repeat in PANEL:
                x,pd,profile=profiles(m,z,view,repeat)
                tag=ev.tag(view,repeat)
                y,duty,projected,mass,full=ev.infer(net,x,pd,ids,'cuda',all_projected=True)
                evidence.append(dict(parent=m['parent'],branch=m['branch'],split=split,domain=tag,signal=ev.digest([x,pd]),
                    targets=ev.digest([classes]),max_lag=profile['max_lag'],hold=profile['held_ticks']))
                if split=='R2':
                    points.append(ev.point(m,z,ids,classes,y,duty,mass,tag,full))
                    events.extend(a for a in ev.event_records(m,tag,classes,y,duty,projected)if a['rule']in RULES)
                    events.extend(extra_reports(m,classes,duty,tag))
                else:tests.extend(scores(m,entry[2],y,duty,projected,tag))
                count+=len(ids)
            put(out/'live.json',dict(phase=split,step=j+1,processed=count,at=now(),elapsed_s=time.perf_counter()-start,
                       samples_s=count/(time.perf_counter()-start),reserved=torch.cuda.max_memory_reserved()/2**20))
    check(len(evidence)==152*19 and count==(217574+7305)*19,'panel mismatch')
    summary=summarize(points,events,tests)
    save(out/'summary.json',summary)
    for k,tabledata in [('inputs',evidence),('points',points),('events',events),('probes',tests)]:table(out/(k+'.csv'),tabledata)
    return dict(ok=True,seed=seed,arm=arm,training_source=r['source'],checkpoint=r['checkpoint'],input_digest=sha(out/'inputs.csv'),
        precision='FP32',cases=len(PANEL),rules=RULES,samples=count,elapsed_s=time.perf_counter()-start,new_physics=0)
if __name__=='__main__':
    arm=sys.argv[1];seed=int(sys.argv[2]);run(f'test-{arm}-{seed}',run_eval,arm,seed)
