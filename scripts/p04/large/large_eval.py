"""Paired LF tests. No training, control or simulated physics.
All durations end at the decision endpoint; event matches additionally require
a genuine touchdown-bound ID and sustained support at the reported time.
"""
from pathlib import Path
import sys,os,time,json,hashlib,traceback,subprocess
from collections import Counter,defaultdict
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(HERE.parent/'force'),str(HERE.parent/'transformers'),str(HERE.parent/'medium'),str(ROOT/'scripts')]
import numpy as np
import torch
from force_data import read,sha,require,save,table,cache_rows,native,report
from large_model import HISTORY,PAIRS,tails,probabilities
from large_data import DESIGN,DOMAINS,labels,corrupt
from large_train import PIN,CACHE,load_net,name,now,BASE,METHODS,SEED
import medium_eval as ev
import medium_p1 as p1
FIRST=65
BATCH=256
CASES=[('clean',0)]+[(v,r)for v in DOMAINS[1:]for r in (0,1)]
def tag(v,r):return v if v=='clean' else v+str(r)
def digest(seq):
    h=hashlib.sha256()
    for a in seq:h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()
def which(pair):
    i=tuple(sorted(int(p)for p in pair))
    require(i in PAIRS,'unexpected support pairing')
    return PAIRS.index(i)
def prep(method,seed):
    k=name(method,seed);job=read(BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'/(k+'.json'))
    require(job['job']==k and job['state']=='ended' and job['exit_code']==0,'unfinished training')
    path=Path(job['runtime'])/'work/p04'/k
    r=read(path/'receipt.json');w=path/'weights.pt'
    require(r['id']==k and r['ok'] and r['checkpoint']==sha(w) and r['optimizer_steps']==4096
            and r['roundtrip'] and r['method']==method and r['seed']==seed and r['manifest']==PIN,'unverified checkpoint')
    require(r['data_sha']==sha(HERE/'large_data.py') and r['train_sha']==sha(HERE/'large_train.py'),'version drift')
    net,c=load_net(w,'cuda')
    require(all(c[k]==r[k]for k in c),'weight metadata')
    return net,r

@torch.inference_mode()
def infer(net,x,pd,ids,device,*,all_projected=False):
    require(np.all(np.diff(ids)>0) and ids.min()>=FIRST and ids.max()<len(x),'clock')
    seq=torch.as_tensor(x,dtype=torch.float32,device=device).unfold(0,HISTORY,1).transpose(1,2)
    proxy=torch.as_tensor(pd,dtype=torch.float32,device=device)
    # rows outside the specified evaluation set stay missing, never zeros
    y=np.full((len(x),4,5),np.nan,dtype=np.float32)
    duty=np.full((len(x),2,2,21),np.nan,dtype=np.float32)
    projected_full=np.full_like(duty,np.nan)
    projected=projected_full[...,-1]
    mass=np.full((len(x),2),np.nan,dtype=np.float32)
    for j in range(0,len(ids),BATCH):
        take=ids[j:j+BATCH];k=torch.as_tensor(take,device=device,dtype=torch.long)
        q,z,logits=net.outputs(seq.index_select(0,k-HISTORY),proxy.index_select(0,k))
        p=net.distribution(logits)
        y[take]=torch.cat((q,z.sigmoid()),-1).cpu().numpy()
        duty[take]=tails(p).cpu().numpy()
        mass[take]=p[...,net.impossible].sum(-1).cpu().numpy()
        pp=probabilities(logits,True) if net.method=='free' else p
        projected_full[take]=tails(pp).cpu().numpy()
    require(all(np.isfinite(a[ids]).all() for a in (y,duty,projected,mass)),'nonfinite predictions')
    require(np.max(np.diff(duty[ids],axis=-1))<1.e-5,'duration reversed')
    if net.method=='ordered':
        require(mass[ids].max()==0. and (duty[ids,:,1]<=duty[ids,:,0]+1.e-5).all(),'ordered support')
    if all_projected:
        require(np.isfinite(projected_full[ids]).all(),"nonfinite projection")
        return y,duty,projected,mass,projected_full
    return y,duty,projected,mass

def event_records(m,tag_,classes,pred,duty,projected):
    rows=[]
    for e in m['events']:
        pair=which(e['pair']);start=max(FIRST,e['lift']);end=e['end'];t0=m['release']
        reason=ev.common.censor(m,e);truth=e['truth_ms']
        # Forty ms of observation since lift is the earliest admissible prediction.
        for rule in ('pair50','pair90','cal50','cal90','median','lower_q10'):
            k=None
            if rule in ('median','lower_q10'):
                col=0 if rule=='lower_q10' else 1
                good=(pred[start:end,e['pair'],col]>=m['threshold']).all(1)
                ix=ev.common.first_run(good,21)
                if ix is not None:k=start+int(ix)
            else:
                v=projected if rule.startswith('cal') else duty[...,-1]
                # cal: normalize the unconstrained joint table over the legal triangle at test time only.
                hit=np.flatnonzero(v[start+20:end,pair,0]>=(.9 if rule.endswith('90') else .5))
                if len(hit):k=start+20+int(hit[0])
            at=None if k is None else 2*(k-t0)
            err=None if reason or k is None or truth is None else at-truth
            label=bool(k is not None and classes[k,pair,0]==21)
            within=bool(err is not None and abs(err)<=10+1.e-7)
            confirmed=bool(err is not None and err>=-1.e-7)
            rows.append(dict(parent=m['parent'],branch=m['branch'],domain=tag_,ordinal=e['ordinal'],rule=rule,
                censor=reason,truth_ms=truth,detected_ms=at,error_ms=err,match10=within,strict=within and confirmed and label,
                reported_before=bool(err is not None and err< -1.e-7),not_sustained=bool(k is not None and not label),
                early10=bool(err is not None and err< -10.),late10=bool(err is not None and err>10.),
                miss=bool(truth is not None and not reason and k is None)))
    return rows
def summary(rows):
    by=defaultdict(list)
    for x in rows:
        if x['error_ms'] is not None:by[x['parent']].append(abs(x['error_ms']))
    ok=[x for x in rows if not x['censor']]
    require(len(ok)==150 and len(rows)==153,'R2 event eligibility')
    return dict(n=len(ok),censored=len(rows)-len(ok),matched_parents=len(by),
        parent_mae_ms=float(np.mean([np.mean(v)for v in by.values()]))if by else None,
        **{k:int(sum(t[k]for t in ok))for k in ('match10','strict','reported_before','not_sustained','early10','late10','miss')})
def macro(rows,keys):
    parents=sorted({v['parent']for v in rows});out={}
    for k in keys:
        per=[]
        for parent in parents:
            q=[r for r in rows if r['parent']==parent]
            denom=sum(r['count_'+k]for r in q)
            if denom:per.append(sum(r['sum_'+k]for r in q)/denom)
        out[k]=float(np.mean(per))if per else None
    return out
POINTS=('force','switch','brier10','brier20','all_intervals','illegitimate_mass',
        'projected_brier10','projected_brier20','projected_all_intervals')
def point(m,z,ids,classes,y,duty,mass,tag_,projected_full):
    truth=classes[ids,:,:,None]>=np.arange(1,22)
    se=(truth-duty[ids])**2
    projected_se=(truth-projected_full[ids])**2
    force=np.abs(y[ids,:,1]-z['y'][ids])
    arrays=[force,force[z['transition'][ids]],se[:,:,0,-1],se[:,:,1,-1],se,mass[ids],
            projected_se[:,:,0,-1],projected_se[:,:,1,-1],projected_se]
    r=dict(domain=tag_,parent=m['parent'],branch=m['branch'])
    for key,v in zip(POINTS,arrays):
        r['count_'+key]=v.size;r['sum_'+key]=float(np.sum(v,dtype=np.float64))
    return r
def probes(m,truth,y,duty,projected,tag_):
    for r in truth:
        k=r['k'];legs=[int(i)for i in r['pair'].split('+')];pair=which(legs)
        a=duty[k,pair,0,-1];b=projected[k,pair,0]
        tests={'pair50':a>=.50,'pair90':a>=.90,'cal50':b>=.50,'cal90':b>=.90,
               'median':(y[k-20:k+1,legs,1]>=r['threshold_N']).all(),
               'lower_q10':(y[k-20:k+1,legs,0]>=r['threshold_N']).all()}
        for key,val in tests.items():
            yield dict(parent=r['parent'],branch=r['branch'],domain=tag_,probe=r['probe'],
                       ordinal=r['ordinal'],pair=r['pair'],k=k,rule=key,label=r['label'],passed=bool(val),
                       joint_p=float(a),projected_p=float(b),target_sha=r['window_sha'])
def challenge(rows):
    hard=[x for x in rows if x['probe']in ('hard_positive','hard_negative')]
    pos=[x for x in hard if x['label']];neg=[x for x in hard if not x['label']]
    require(len(pos)==106 and len(neg)==96 and len(rows)==414,'P1 probe drift')
    def err(xs):
        ids=sorted(set(r['parent']for r in xs))
        return float(np.mean([np.mean([r['passed']!=r['label']for r in xs if r['parent']==k])for k in ids]))
    a=err(pos);b=err(neg)
    return dict(n_neg=96,n_pos=106,false_pos=sum(x['passed']for x in neg),false_neg=sum(not x['passed']for x in pos),
                fpr_parent=b,fnr_parent=a,balanced_error=.5*(a+b))
def summarize(points,events,tests):
    out={}
    for v,r in CASES:
        t=tag(v,r);m=[p for p in points if p['domain']==t];require(len(m)==88,'stress rows')
        es={};p1stats={}
        for rule in ('pair50','pair90','cal50','cal90','median','lower_q10'):
            es[rule]=summary([a for a in events if a['domain']==t and a['rule']==rule])
            p1stats[rule]=challenge([a for a in tests if a['domain']==t and a['rule']==rule])
        out[t]=dict(pressure_parent=macro(m,POINTS),events=es,challenge=p1stats)
    return out

def run(method,seed,dest,rev):
    net,r=prep(method,seed)
    torch.set_num_threads(1);torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.monotonic()
    meta=dict(id=dest.name,source=rev,model_source=r['source'],checkpoint=r['checkpoint'],method=method,
              seed=seed,scorer_sha=sha(__file__),manifest=PIN,domain_config=DESIGN,first_tick=65,
              sampled=r['sample_sha256'],domain_sample_sha=r['domain_sample_sha'],initial=r['initial_sha256'],
              cases=CASES,precision='FP32',new_physics=0,optimizer_steps=0,stages='R1 validation,R2 stress,P1 challenge',
              deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False,closed_loop=False)
    save(dest/'start.json',meta)
    # Old common protocol for both splits, without modification.
    classic,records=ev.score(CACHE,net,method,seed,'cuda',65)
    classic['weight_sha']=r['checkpoint']
    path=dest/'common';path.mkdir()
    ev.write_score(path,classic,records)
    del records
    report(dict(phase='common',roster=classic['roster_sha256']))
    points=[];events=[];tests=[];checks=[];gate_rows=[]
    def progress(k,n):
        if n%8==0:
            z=dict(id=dest.name,source=rev,phase=k,record=n,elapsed_s=time.monotonic()-start,at=now())
            report(z);save(dest/'live.json',z)
    for i,(m,z) in enumerate(cache_rows(CACHE,{'stress'})):
        classes=labels(m,z);ids=np.arange(FIRST,m['n'])
        for v,rpt in CASES:
            x,pd,p=corrupt(m,z,v,rpt);t=tag(v,rpt)
            y,duty,projected,mass,full=infer(net,x,pd,ids,'cuda',all_projected=True)
            points.append(point(m,z,ids,classes,y,duty,mass,t,full))
            events.extend(event_records(m,t,classes,y,duty,projected))
            checks.append(dict(split='R2',domain=t,parent=m['parent'],branch=m['branch'],seed_key=p['key'],
                 max_lag=p['max_lag'],held_ticks=p['held_ticks'],signal=digest([x,pd]),labels=digest([classes])))
        progress('R2',i+1)
    for i,(m,z,truth,gate,ids)in enumerate(p1.iter_sources()):
        legs,limit,eligible,allowed,_=gate
        jj=np.flatnonzero(eligible)
        for v,rpt in CASES:
            x,pd,p=corrupt(m,z,v,rpt);t=tag(v,rpt)
            y,duty,projected,mass=infer(net,x,pd,ids,'cuda')
            tests.extend(probes(m,truth,y,duty,projected,t))
            checks.append(dict(split='P1',domain=t,parent=m['parent'],branch=m['branch'],seed_key=p['key'],
                 max_lag=p['max_lag'],held_ticks=p['held_ticks'],signal=digest([x,pd]),
                 labels=digest([np.asarray([a['label'] for a in truth],dtype=bool)])))
            for k in jj:
                pair=which(legs[k]);score=duty[k,pair,1,-1];cal=projected[k,pair,1]
                gate_rows.append(dict(domain=t,parent=m['parent'],branch=m['branch'],tick=int(k),native=bool(allowed[k]),
                        projected_p20=float(cal),projected_veto50=bool(allowed[k]and cal<.5),
                        projected_veto90=bool(allowed[k]and cal<.9),p20=float(score),would_veto50=bool(allowed[k]and score<.5),would_veto90=bool(allowed[k]and score<.9)))
        progress('P1',i+1)
    results=summarize(points,events,tests)
    require(len(gate_rows)==549*len(CASES),'candidate identity')
    for t,v in results.items():
        subset=[r for r in gate_rows if r['domain']==t]
        v.update(gate={k:sum(x[k] for x in subset)for k in ('native','would_veto50','would_veto90','projected_veto50','projected_veto90')})
    for key,rows in [('windows',points),('events',events),('probes',tests),('gates',gate_rows),('input_hashes',checks)]:
        table(dest/(key+'.csv'),rows)
    save(dest/'summary.json',dict(meta,roster_sha=classic['roster_sha256'],obs_hash=sha(dest/'input_hashes.csv'),
        results=results,scope='Same frozen trajectories. Predicted durations do not authorize any motion. Domains and repetitions share parents.'))
    save(dest/'receipt.json',dict(meta,ok=True,completed=now(),elapsed_s=time.monotonic()-start,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,files={str(p.relative_to(dest)):sha(p)for p in dest.rglob('*')if p.is_file()}))
    report(dict(id=dest.name,closed=True))
def main(method,seed):
    require(method in METHODS and seed==SEED and os.getenv('W61_SLOTS')and os.getenv('CODEX_HOOK')=='0','identity')
    rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    out=ROOT/'work/p04'/f'P04-dev-LFeval-{method}-{seed}'
    require(ROOT.parent==BASE and ROOT.name=='MCP-RL-p04-'+rev[:12] and (out.parent/(out.name+'.issued')).read_text().strip()==rev,'frozen')
    out.mkdir(exist_ok=False)
    try:run(method,seed,out,rev)
    except Exception as e:
        save(out/'error.json',dict(id=out.name,message=str(e),traceback=traceback.format_exc(),at=now()))
        raise
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
