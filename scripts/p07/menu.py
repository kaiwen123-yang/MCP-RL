"""Offline menu evaluation. Unit = observed same-prefix group, not arm pair.
A menu contains real, different configuration vectors at one decision time.
One causal encoder evaluation per menu and view. The ragged candidate list
is scored in parallel without padding and without changes to the controller.
"""
from p07.common import *
from p07 import force as ref, force_net, comparison, stress, corpus
from collections import defaultdict, Counter
import numpy as np
import torch

ARMS=ref.ARMS+comparison.ARMS
VIEWS=('same','lag08','lag12','lag20')
KEYS=('parent','group','trial','tick','swing','split','offset_ms','horizon_ms',
      'status','pre_peak','pre_impulse','first_risk_ms','follow_ms')
PRED=('peak_hat_N','impulse_hat_Ns','predicted_time_ms','p_confirm','p_risk')
EPS=dict(peak_hat_N=1.e-4,impulse_hat_Ns=1.e-6,predicted_time_ms=.001,
         p_confirm=1.e-6,p_risk=1.e-6)


def verified_model(arm,seed,device,info):
    check(arm in ARMS and seed in ref.AGE,'unknown menu arm or seed')
    primary=arm in ref.ARMS
    task=PREFIX+f'{"final" if primary else "compare"}-{arm}-{seed}'
    path,r=complete(task)
    check(r['arm']==arm and r['seed']==seed and r['steps']==r['optimizer_steps']==2048
          and r['roundtrip'] and r.get('simulation_steps',0)==0 and not r['closed_loop'],
          'invalid endpoint')
    for key,digest in [('weights.pt','checkpoint'),('predictions.npz','prediction_sha')]:
        check(r[digest]==r['files'][key]==sha(path/key),'frozen artifact '+key)
    loader=ref.load if primary else comparison.load
    net,cfg=loader(path/'weights.pt',device='cpu')
    check(cfg['arm']==arm and cfg['seed']==seed and cfg['selection']=='final-only' and
          cfg['corpus']==info and cfg['corpus']['actions']==list(corpus.ACTION) and
          cfg['steps']==2048 and ref.digest(net)==r['weight_digest'] and
          net.action_on==(arm not in ('plain','role')),'endpoint binding')
    return net.to(device).eval(),path/'predictions.npz',dict(job=task,receipt=sha(path/'receipt.json'),
        checkpoint=r['checkpoint'],prediction_sha=r['prediction_sha'],frozen=r['source'],
        fit_source=cfg['source'],encoder=cfg['code'],arm=arm,seed=seed)


def history(d,a,splits,info):
    path,r=complete(PREFIX+'stress-data')
    file=path/'past.npz'
    check(r['files']['past.npz']==sha(file) and r['original']==info['dataset'],'held history binding')
    with np.load(file,allow_pickle=False) as z:buf=dict(z)
    ids=buf['ids']
    check(np.array_equal(ids,splits[2]) and np.all(a['split'][ids]==2),'history split')
    x,pd=stress.view(buf,'same')
    check(np.array_equal(x,d['x'].numpy()[ids]) and np.array_equal(pd,d['pd'].numpy()[ids]),
          'missing source packets or PD9 drift')
    return buf,dict(job=r['id'],file=r['files']['past.npz'],receipt=sha(path/'receipt.json'))


def valid_menus(d,a,ids,pairs):
    by=defaultdict(list)
    for i in ids:by[int(a['group'][i])].append(int(i))
    usable=d['mark_ok'].numpy()
    pairrows=set(map(int,pairs.reshape(-1)))
    out=[]
    count=Counter()
    for g,ii in sorted(by.items()):
        idx=np.asarray(ii,dtype=np.int64)
        acts=a['action'][idx]
        if len(ii)<2:
            count['singleton']+=1
            continue
        if len(np.unique(acts,axis=0))!=len(ii):
            count['repeated_configuration']+=1
            continue
        # Never remove an unfavorable candidate to make a menu look complete.
        if not usable[idx].all():
            count['insufficient_window']+=1
            continue
        check(all(i in pairrows for i in ii) and
              all((a[k][idx]==a[k][ii[0]]).all() for k in
                  ('parent','split','swing','tick','role','offset_ms','horizon_ms')) and
              len(set(a['trial'][idx]))==len(ii),'not a matched prefix')
        out.append(idx)
    count['eligible']=len(out)
    count['groups']=len(by)
    count['candidate_rows']=sum(map(len,out))
    return out,dict(count)


def command_audit(a,menus,info):
    # Read only the selected J6 source traces. This outcome-only check never
    # enters the model, menu construction or predicted ranking.
    path,r=complete(PREFIX+'corpus')
    check(sha(path/'meta.json')==info['metadata']==r['files']['meta.json'],'source manifest')
    m=read(path/'meta.json')
    trials=m['trials']
    requests=defaultdict(list)
    for ix in menus:
        for i in ix:requests[int(a['trial'][i])].append(int(i))
    fingerprints={}
    for j,ids in requests.items():
        tr=trials[j]
        f=BASE/tr['source']
        check(f.resolve()==f and BASE in f.parents and sha(f/'result.json')==tr['sha256'],'source receipt')
        doc=read(f/'result.json')
        check(sha(f/'signals.npz')==tr['signals']==doc['clock_sha256'] and
              doc['arm']==tr['arm'] and doc['duration']==tr['card'],'command binding')
        with np.load(f/'signals.npz',allow_pickle=False) as z:ctrl=z['applied_ctrl']
        for i in ids:
            check(int(tr['parent'])==int(a['parent'][i]) and
                  np.array_equal(corpus.action(tr),a['action'][i]),'configuration binding')
            k=int(a['tick'][i])-doc['window'][0]
            check(0<=k<len(ctrl),'command query')
            fingerprints[i]=(ctrl,k,int(a['horizon_ms'][i])//2)
    results={}
    for ix in menus:
        rows=[fingerprints[int(i)] for i in ix]
        end=min(min(len(y)-k,h) for y,k,h in rows)
        full=all(end==h for _,_,h in rows)
        controls=np.stack([y[k:k+end] for y,k,_ in rows])
        check(end>0 and np.isfinite(controls).all(),'actual execution evidence')
        changed=np.flatnonzero((controls!=controls[0]).any((0,2)))
        pre_min=min(int(np.ceil(a['pre_valid_ms'][i]/2)) for i in ix)
        until=min(end,pre_min)
        results[int(a['group'][ix[0]])]=dict(actual_full=bool(full),observed_ticks=end,
            commands_equal_until_min_pre=bool(pre_min>0 and pre_min<=end and
                np.array_equal(controls[:,:until],np.broadcast_to(controls[0,:until],controls[:,:until].shape))),
            identical_full_commands=bool(full and not len(changed)),
            first_command_delta_ms=int(changed[0])*2 if len(changed) else None,
            distinct_command_paths=len({hashlib.sha256(y.tobytes()).digest() for y in controls}))
    return results


def build(d,a,splits,pairs,info,buf,limit=None):
    views={};dropped={};audit=[]
    for split in (1,2):
        name=ref.SPLITS[split]
        group,stats=valid_menus(d,a,splits[split],pairs[split])
        if limit is not None:
            # CPU integration tests only, deterministic first/middle/last sample.
            group=[group[int(i)] for i in np.linspace(0,len(group)-1,min(limit,len(group)),dtype=int)]
        audit.extend(group)
        dropped[name]=stats
        for mode in VIEWS if split==2 else ('same',):
            if mode=='same':
                x,pd=d['x'].numpy(),d['pd'].numpy()
            else:
                x,pd=stress.view(buf,mode)
            key=name+'_'+mode
            keep=[];obs=[];pri=[];excluded=[]
            for ids in group:
                sel=ids if mode=='same' else np.searchsorted(buf['ids'],ids)
                if mode!='same':check(np.array_equal(buf['ids'][sel],ids),'delayed ID')
                if not ((x[sel]==x[sel[0]]).all() and (pd[sel]==pd[sel[0]]).all()):
                    excluded.append(int(a['group'][ids[0]]))
                    continue
                keep.append(ids);obs.append(x[sel[0]]);pri.append(pd[sel[0]])
            check(keep and (mode!='same' or not excluded),'no valid histories')
            dropped[key]=dict(excluded_history_mismatch=excluded,groups=len(keep),queries=sum(map(len,keep)))
            views[key]=(keep,np.stack(obs),np.stack(pri))
    return views,dropped,command_audit(a,audit,info)


def pack(views,a):
    ids=[];xs=[];pd=[];groups=[];slices={};names=[]
    for name,(menus,x,p) in views.items():
        lo=len(ids)
        for ix in menus:
            start=len(ids)
            ids.extend(ix)
            groups.append((start,len(ids)))
            names.append(name)
        slices[name]=(lo,len(ids))
        xs.append(x);pd.append(p)
    ids=np.asarray(ids,np.int64)
    lengths=np.array([j-i for i,j in groups],np.int64)
    history=np.repeat(np.arange(len(groups)),lengths)
    first=np.repeat(np.array([i for i,j in groups]),lengths)
    check(len(history)==len(ids) and np.all((a['action'][ids]==0)|(a['action'][ids]==1)),
          'invalid action features')
    return dict(ids=ids,groups=groups,names=names,slices=slices,history=history,first=first,
        x=np.concatenate(xs),pd=np.concatenate(pd),role=a['role'][ids],action=a['action'][ids],
        offset=a['offset_ms'][ids],horizon=(a['horizon_ms'][ids]/2).astype('int64'))


@torch.inference_mode()
def batch_query(net,b,device,encode_cap=1536,query_cap=None):
    # Reuse each causal representation over the corresponding ragged menu.
    # Keep exact real candidate counts, with no replicated padding.
    if query_cap is None:query_cap=768 if net.arm=='independent' else 1536
    t={k:torch.as_tensor(b[k],device=device) for k in
       ('x','pd','role','action','offset','horizon','history','first')}
    check(not net.training and len(b['groups'])==len(t['x']),'eval only')
    hs=torch.cat([net.encode(z) for z in t['x'].split(encode_cap)])
    results=defaultdict(list)
    # Negative control: all candidates get the same (first) real action.
    # The intervention removes plan differences, it is not a new action.
    start=0;counts=[]
    while start<len(b['groups']):
        j=start+1
        lo=b['groups'][start][0]
        while j<len(b['groups']) and b['groups'][j][1]-lo<=query_cap:j+=1
        hi=b['groups'][j-1][1]
        ix=slice(lo,hi)
        hist=t['history'][ix]
        z=hs.index_select(0,hist)
        p=t['pd'].index_select(0,hist)
        for suffix,actions in (('',t['action'][ix]),('_same_plan',t['action'].index_select(0,t['first'][ix]))):
            y=net.query(z,p,t['role'][ix],actions,t['offset'][ix])
            u=force_net.forecast(y,t['horizon'][ix])
            for k,v in zip(PRED,(u['levels'][:,0,1]*180.,u['levels'][:,1,1]*.6,
                                 u['time_ms'],u['p_confirm'],u['p_risk'])):
                results[k+suffix].append(v)
            del y,u
        counts.append(hi-lo)
        start=j
    v={k:torch.cat(l).cpu().numpy() for k,l in results.items()}
    check(all(np.isfinite(y).all() for y in v.values()),'non-finite forecast')
    checks={}
    for suffix in (('_same_plan',) if net.action_on else ('_same_plan','')):
        for k in PRED:
            x=v[k+suffix]
            delta=float(np.max(abs(x-x[b['first']])))
            checks[k+suffix]=delta
            check(delta<=EPS[k]*4,'plan-independent drift '+k)
    return v,dict(unique_encoder_rows=len(hs),observed_queries=len(b['ids']),batch_sizes=counts,
                  zero_plan_max_differences=checks,zero_plan_control_queries=len(b['ids']))

def original_check(path,a,b,v,device):
    same=np.array([name.endswith('_same') for name in b['names']])[b['history']]
    ids=b['ids'][same]
    check(len(ids)>0,'missing nominal queries')
    err={}
    with np.load(path,allow_pickle=False) as gold:
        for k in KEYS:
            check(np.array_equal(gold[k][ids],a[k][ids]),'endpoint truth '+k)
        check(np.array_equal(gold['observed_time_ms'][ids],a['time_ms'][ids]),'truth clock')
        for k in PRED:
            err[k]=float(np.max(abs(v[k][same]-gold[k][ids])))
    check(err['p_confirm']<.001 and err['p_risk']<.001 and err['peak_hat_N']<.10 and
          err['impulse_hat_Ns']<.002 and err['predicted_time_ms']<.5,
          'clean forecast drift: '+str(err))
    return err


def mean(y):
    return float(np.mean(y)) if len(y) else None


def summarize_one(a,b,v,lo,hi,name,audit):
    z=slice(lo,hi)
    ids=b['ids'][z]
    first=ids[0]
    peak=a['pre_peak'][ids].astype(float)
    impulse=a['pre_impulse'][ids].astype(float)
    timing=a['time_ms'][ids].astype(float)
    confirmed=a['status'][ids]==1
    risk=(a['first_risk_ms'][ids]>=0).astype(float)
    pr=v['p_risk'][z].astype(float)
    pc=v['p_confirm'][z].astype(float)
    time=v['predicted_time_ms'][z].astype(float)
    p=v['peak_hat_N'][z].astype(float)
    h=v['impulse_hat_Ns'][z].astype(float)
    psel=p<=p.min()+EPS['peak_hat_N']
    isel=h<=h.min()+EPS['impulse_hat_Ns']
    rsel=pr<=pr.min()+EPS['p_risk']
    err=time[confirmed]-timing[confirmed]
    group=int(a['group'][first])
    record=dict(view=name,group=group,parent=int(a['parent'][first]),swing=int(a['swing'][first]),
        offset_ms=int(a['offset_ms'][first]),tick=int(a['tick'][first]),n=len(ids),
        trial_ids=a['trial'][ids].tolist(),corpus_rows=ids.tolist(),
        peak_mae_N=mean(abs(p-peak)),impulse_mae_Ns=mean(abs(h-impulse)),
        p_risk_brier=mean((pr-risk)**2),confirm_brier=mean((pc-confirmed.astype(float))**2),
        time_mae_ms=mean(abs(err)),time_bias_ms=mean(err),within10=mean(abs(err)<=10),
        n_confirmed=int(confirmed.sum()),n_risk=int(risk.sum()),
        fp=int(((risk==0)&(pr>=.5)).sum()),fn=int(((risk==1)&(pr<.5)).sum()),
        observed_span_N=float(np.ptp(peak)),predicted_span_N=float(np.ptp(p)),
        observed_impulse_span_Ns=float(np.ptp(impulse)),predicted_impulse_span_Ns=float(np.ptp(h)),
        peak_ties=int(psel.sum()),impulse_ties=int(isel.sum()),risk_ties=int(rsel.sum()),
        peak_selected_N=mean(peak[psel]),oracle_min_N=float(peak.min()),
        peak_regret_N=mean(peak[psel]-peak.min()),
        uniform_peak_regret_N=mean(peak-peak.min()),
        impulse_regret_Ns=mean(impulse[isel]-impulse.min()),
        uniform_impulse_regret_Ns=mean(impulse-impulse.min()),
        risk_regret=mean(risk[rsel]-risk.min()),
        peak_choice_impulse_regret_Ns=mean(impulse[psel]-impulse.min()),
        peak_choice_risk=mean(risk[psel]),uniform_risk=mean(risk),
        peak_within_1N=mean(peak[psel]<=peak.min()+1.),
        selected_time_delta_ms=mean(timing[psel]-timing.mean()) if confirmed.all() else None,
        **audit[group])
    return record


METRICS=('peak_mae_N','impulse_mae_Ns','p_risk_brier','confirm_brier','time_mae_ms',
    'time_bias_ms','within10','peak_regret_N','uniform_peak_regret_N',
    'impulse_regret_Ns','uniform_impulse_regret_Ns','risk_regret','peak_choice_risk',
    'uniform_risk','peak_choice_impulse_regret_Ns','peak_within_1N','selected_time_delta_ms',
    'observed_span_N','predicted_span_N','predicted_impulse_span_Ns')


def aggregate(rows):
    n=len(rows)
    out=dict(groups=n,candidates=sum(r['n'] for r in rows),parents=len({r['parent'] for r in rows}),
             confirmed=sum(r['n_confirmed'] for r in rows),risk_positive=sum(r['n_risk'] for r in rows),
             fp=sum(r['fp'] for r in rows),fn=sum(r['fn'] for r in rows),
             peak_argmin_ties=sum(r['peak_ties']>1 for r in rows),
             time_groups=sum(r['time_mae_ms'] is not None for r in rows))
    out.update({key:mean([r[key] for r in rows if r[key] is not None]) for key in METRICS})
    # Each menu carries unit weight, each observed candidate 1/menu_size.
    neg=sum(1.-r['n_risk']/r['n'] for r in rows)
    pos=sum(r['n_risk']/r['n'] for r in rows)
    out['fpr']=sum(r['fp']/r['n'] for r in rows)/neg if neg else None
    out['fnr']=sum(r['fn']/r['n'] for r in rows)/pos if pos else None
    out['gain_over_uniform_N']=out['uniform_peak_regret_N']-out['peak_regret_N'] if n else None
    out['gain_over_uniform_Ns']=out['uniform_impulse_regret_Ns']-out['impulse_regret_Ns'] if n else None
    return out


def calibration(risk,prob,w):
    bins=[]
    ece=0.
    where=np.clip((prob*10).astype(int),0,9)
    for i in range(10):
        hit=where==i
        mass=w[hit].sum()
        avg=lambda z:float(z[hit]@w[hit]/mass) if mass else None
        pred,obs=avg(prob),avg(risk)
        if mass:ece+=mass*abs(pred-obs)
        bins.append(dict(index=i,n=int(hit.sum()),weight=float(mass),predicted=pred,observed=obs))
    return dict(ece=float(ece/w.sum()),bins=bins)


def report(a,b,v,audit):
    rows=[summarize_one(a,b,v,lo,hi,name,audit)
          for (lo,hi),name in zip(b['groups'],b['names'])]
    scores={}
    weight=np.array([1/r['n'] for r in rows])[b['history']]
    for name,(lo,hi) in b['slices'].items():
        sub=[r for r in rows if r['view']==name]
        ids=b['ids'][lo:hi]
        w=weight[lo:hi]
        risk=(a['first_risk_ms'][ids]>=0).astype(float)
        pred=v['p_risk'][lo:hi].astype(float)
        check(np.isclose(w.sum(),len(sub)),'menu weights')
        overall=aggregate(sub)
        by={}
        for u in sorted(set(a['parent'][ids])):
            ix=a['parent'][ids]==u
            by[str(int(u))]=dict(aggregate([r for r in sub if r['parent']==u]),
                calibration=calibration(risk[ix],pred[ix],w[ix]))
        primary={key:mean([entry[key] for entry in by.values() if entry[key] is not None])
                 for key in (*METRICS,'gain_over_uniform_N','gain_over_uniform_Ns')}
        scores[name]=dict(overall=overall,by_parent=by,parent_equal_mean=primary,
            by_offset={str(i):aggregate([r for r in sub if r['offset_ms']==i])for i in corpus.OFFSETS},
            calibration=calibration(risk,pred,w),
            informative=aggregate([r for r in sub if r['observed_span_N']>=1.]),
            unchanged_peak=aggregate([r for r in sub if r['observed_span_N']<=1e-4]),
            equal_control_full=aggregate([r for r in sub if r['identical_full_commands']]),
            equal_control_before_first_endpoint=aggregate([r for r in sub if r['commands_equal_until_min_pre']]),
            incomplete_control_window=aggregate([r for r in sub if not r['actual_full']]))
    return scores,rows


def write_readback(out,a,b,v,rows,summary):
    ids=b['ids']
    # Keep prediction clock distinct from observed clock in every archive.
    arrays=dict(v,observed_time_ms=a['time_ms'][ids],candidate_row=ids,
        menu=b['history'],action=a['action'][ids],role=a['role'][ids],
        menu_view=np.asarray(b['names']),first=b['first'],**{k:a[k][ids] for k in KEYS})
    check('time_ms' not in arrays and len(rows)==len(b['groups']),'clock fields')
    file=out/'predictions.npz'
    np.savez_compressed(file,**arrays)
    with np.load(file,allow_pickle=False) as z:
        check(set(z.files)==set(arrays) and all(np.array_equal(z[k],x) for k,x in arrays.items()),
              'prediction readback')
    for key,value in [('groups',rows),('scores',summary)]:
        f=out/(key+'.json')
        put(f,value)
        check(read(f)==json.loads(json.dumps(value,allow_nan=False)),key+' readback')
    return sha(file)


def evaluate(out,rev,arm,seed,device='cuda',limit=None):
    torch.set_num_threads(1)
    check(device in ('cuda','cpu') and ((device=='cuda')==(limit is None)),'worker/test separation')
    if device=='cuda':
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    put(out/'live.json',dict(step=0,at=now(),phase='binding frozen endpoints'))
    d,a,ids,pairs,info=ref.data('cpu')
    buf,history_binding=history(d,a,ids,info)
    net,original,binding=verified_model(arm,seed,device,info)
    views,dropped,audit=build(d,a,ids,pairs,info,buf,limit)
    b=pack(views,a)
    del d,views,buf
    put(out/'live.json',dict(step=1,at=now(),phase='ragged menus',queries=len(b['ids'])))
    v,batch=batch_query(net,b,device)
    drift=original_check(original,a,b,v,device)
    metrics,rows=report(a,b,v,audit)
    summary=dict(at=now(),model=binding,training=info,stress=history_binding,
        coverage=dropped,batches=batch,nominal_drift=drift,views=metrics,
        protocol='S7 held val/test. Each menu is an exact-prefix group with distinct observed action codes. All candidates need an observable mark, no deletion inside a menu. No pair expansion.',
        limits='Observed configurations only; same physical prefix is not a randomized intervention. Same parents, swings and offsets recur across views. No forecasting results issue commands.',
        delay='Only test has the verified 75-frame buffer. Shift entire upstream input including PD9, adjust age; discard a menu if any delayed history differs. No action is resimulated.',
        regret='Minimum predicted pre-takeover old-foot single-foot peak N or separate 4ms impulse Ns. Average realized value over numerical ties minus realized minimum. Uniform means equal probability per available plan. Cross-objective risk and impulse for peak choice also retained.',
        weighting='Each menu one vote, equal weight inside it. Rates use menu-weighted exposures, fp/fn are raw counts. Parent means are descriptive. Confirmation time errors use confirmed only. ECE uses ten equal-width probability bins.',
        ties=EPS,negative_control='Same action for every candidate at a fixed history. Independent comparisons also report actual command equality; shared outputs at different planned inputs are not assumed.',
        diagnostic='Strict old-foot >180 N before 40ms confirmation. Observed peak span >=1N reported separately. No selection on holdout.',
        cpu_sample=limit)
    digest=write_readback(out,a,b,v,rows,summary)
    brief={k:t['overall'] for k,t in metrics.items()}
    put(out/'live.json',dict(at=now(),step=2,phase='complete',test=brief['test_same']))
    return dict(ok=True,arm=arm,seed=seed,model=binding['job'],weight=binding['checkpoint'],
        simulation_steps=0,policy_updates=0,closed_loop=False,roundtrip=True,views=list(brief),
        prediction_sha=digest,groups=len(rows),summary=brief,unique_histories=batch['unique_encoder_rows'],
        queries=len(b['ids']),cpu_sample=limit,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/1048576 if device=='cuda' else 0.)


if __name__=='__main__':
    arm,s=sys.argv[1:]
    run(f'menu-{arm}-{s}',evaluate,arm,int(s))
