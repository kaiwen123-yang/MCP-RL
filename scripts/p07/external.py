"""Independent offline J7 readout on frozen J6 predictive models. No control imports."""
from p07.common import *
from p07 import corpus as c
from collections import Counter, defaultdict
from itertools import combinations
import numpy as np

JREV = '18f75006b39a25fac46bafabd0a1485c57631ddc'
JROOT = BASE/('MCP-RL-p04-'+JREV[:12])
JDIR = JROOT/'work/p04'
PLAN = JDIR/'p07j-grid/plan.json'
PLAN_SHA = 'f99f8d4c621e6f5ea5207ddd249cac3bda3f2866730f4e810bdababf10e75405'
MANIFEST = '53a7c41cc64786017b614e0a986e93a950b107f076215cecb1a0fac466d95b91'
CORPUS_SHA = 'a82ce24e47230a5eda269b2452c4329db36cd73aa33d99841bbbcb64559fc48b'
GRID = dict(base=(1,False),masked=(1,True),late=(5,False),both=(5,True))
CARDS = ('short_brake','hidden_hold')
KNOWN = {'base':'blind', 'both':'combined'}
ARK = ('plain','role','action','joint','independent','full','tiny')
PARENTS = list(range(112,128))
TWINS = list(range(112,116))
CODES = {arm:c.action(dict(phase='I',arm=k)) for arm,k in KNOWN.items()}

def provenance():
    check(sha(c.__file__)==CORPUS_SHA,'causal extraction changed')
    check(sha(PLAN)==PLAN_SHA,'unexpected J7 plan')
    plan=read(PLAN)
    check(plan['source']==JREV and plan['sha']==MANIFEST and plan['order']==PARENTS and
          plan['twins']==TWINS and plan['grid']=={k:list(v) for k,v in GRID.items()},'J7 design')
    code={'design':'cee8597880b7f23eb7f2643ff94f5fc50d1e0bc4be9ba2f9abc462cc973a2c41',
          'grid':'3535c54673f8845cadda99ccc1a56f56bfb0471f1d2d7147787a097ec5e819b3',
          'run':'5b45515f611f6c3d39a44be284d7263f306574e7e08935928cce284cd53e2a00'}
    for k,v in code.items():
        check(sha(JROOT/'scripts/p07j'/(k+'.py'))==v,'frozen grid code '+k)
    old,rec=complete(PREFIX+'corpus')
    for k in ('meta.json','corpus.npz'):
        check(sha(old/k)==rec['files'][k],'training corpus '+k)
    meta=read(old/'meta.json')
    check(meta['action']==list(c.ACTION) and meta['version']=='J6-events-v1','action schema')
    with np.load(old/'corpus.npz',allow_pickle=False) as z:
        check(not set(z['parent']).intersection(PARENTS),'training/test parent overlap')
        actions=z['action'][z['split']==0]
        counts={k:int((actions==plan0).all(1).sum()) for k,plan0 in CODES.items()}
        check(min(counts.values())>0,'unseen action in common comparison')
    return plan,dict(source=rec['source'],dataset=rec['files']['corpus.npz'],
                     metadata=rec['files']['meta.json'],action_count=counts)

def parent_record(spec,queue):
    p=spec['parent']
    name=f'P04-dev-J7-grid-{p}'
    job=POOL/(name+'.json');f=JDIR/name
    ticket=read(job)
    check(ticket['state']=='ended' and ticket['job']==name and ticket['exit_code']==0 and
          Path(ticket['runtime'])==JROOT and
          ticket['command'][1:]==['-B','-u','-m','p07j.run','grid',str(p)] and
          (JDIR/(name+'.issued')).read_text().strip()==JREV,'J7 lease '+name)
    receipt=f/'result.json'
    proof=queue['rows'][name]
    check(proof['state']=='done' and proof['result_sha']==sha(receipt) and
          proof['ticket_sha']==sha(job),'unsettled J7 parent '+name)
    doc=read(receipt)
    check(doc['id']==name and doc['source']==JREV and doc['manifest']==MANIFEST and not doc['blocked']
          and doc['planned']==spec['planned']==len(doc['rows'])+doc['unissued']
          and spec==read(f/'assignment.json'),'J7 parent identity '+name)
    scores=dict(rows={},pairs={},errors={})
    if doc.get('measures_sha'):
        check(sha(f/'measures.json')==doc['measures_sha'],'J7 measures '+name)
        scores=read(f/'measures.json')
    check(doc['status'] in ('complete','no_source','no_decision'),'technical error '+name)
    check(doc['status']=='complete' or not doc['rows'],'unexplained partial parent')
    return f,doc,scores,dict(parent=p,job=name,status=doc['status'],reason=doc.get('reason'),
             planned=doc['planned'],unissued=doc['unissued'],ticket_sha=sha(job),
             receipt_sha=sha(receipt),measure_sha=doc.get('measures_sha'),
             route=spec['route'],medium=spec['medium'],tier=spec['domain']['tier'])

def branch_record(f,r,arm,card):
    # Check treatment eligibility from the executed J7 evidence, never use
    # individual edits or terrain as input.
    first,mask=GRID['base' if arm=='twin' else arm]
    check(r['arm']==arm and r['duration']==card and r['j7']['first_allowed']==first
          and r['j7']['exclude_soft']==mask and r['window'][1]-r['window'][0]==
          (250 if card=='short_brake' else 750),'grid mismatch')
    check(r['model']['binding']['id']=='P04-dev-X5-fit-both-7661' and
          r['model']['profile']=='clean' and r['model']['method']=='lf' and
          tuple(r['model']['legs'])==c.LEGS and r['model']['binding']['history']==65,
          'different estimator')
    check(sha(f/'impact.npz')==r['impact']['evidence'] and
          sha(f/'signals.npz')==r['clock_sha256'] and
          sha(f.parent/'parent.json')==r['parent_sha256'],'source mismatch '+str(f))
    with np.load(f/'impact.npz',allow_pickle=False) as z:
        ed=z['edits']
        check((ed[:,2]>=first).all() and (not mask or not ed[:,3].any()) and
              int(ed[:,3].sum())==r['j7']['soft_edits'],'intervention evidence')
    return len(ed)

def extract(f,r,p,card,arm,trial,groups):
    # This is corpus.branch's input and label pipeline with an explicit 2-bit
    # factorial ledger. Unknown conditions are NEVER mapped to a training code.
    mass=read(f.parent/'parent.json')['mass']
    a,b=r['window']
    z=c.check_clock(f,r,a)
    with np.load(f/'signals.npz',allow_pickle=False) as src:
        raw=src['raw_fz'].astype(float);ctrl=src['applied_ctrl']
    check(len(raw)==r['steps'] and raw.shape[1]==4,'force chronology')
    with np.load(f/'domain-physics.npz',allow_pickle=False) as src:
        ext=src['samples']
    check(len(ext)>=len(raw),'external load count')
    with np.load(f/'trajectory.npz',allow_pickle=False) as src:
        body=src['control'][:,:38].copy()
    hashes=[hashlib.sha256() for _ in range(6)]
    prev=0
    for num,start,end,legs,runs,first,incomplete in c.handovers(r,raw,mass):
        limit=start*10+c.HORIZON*5
        stop=min(limit,end)
        for offset in c.OFFSETS:
            k=start+offset//2
            begin=k*10
            if stop-begin<10 or (first is not None and first<begin):continue
            x,pd,age,repeat=c.obs(z,k,65)
            check(prev<=k<=min(len(ctrl),len(body)),'prefix chronology')
            # Match histories through completed step k-1. Never hash the
            # candidate's future command/force to decide whether a pair exists.
            v=prev+66 if prev else 0
            for h,y in zip(hashes,(raw[prev*10:begin],ctrl[prev:k],ext[prev*10:begin],
                                     body[prev:k],z['received'][v:k+66],z['source_index'][v:k+66])):
                h.update(y.tobytes())
            prev=k
            key=(p,r['parent_sha256'],card,num,k,start,tuple(legs),*(h.digest() for h in hashes),
                 pd.tobytes())
            group=groups.setdefault(key,len(groups))
            target=c.labels(raw,begin,stop,legs,runs[begin-start*10:],first,incomplete,limit)
            yield dict(x=x,pd=pd,age=age,repeat=repeat,role=[int(j in legs) for j in range(4)],
                       action=CODES.get(arm,[-1]*len(c.ACTION)),known=int(arm in KNOWN),
                       trial=trial,group=group,parent=p,condition=list(GRID).index(arm),
                       card=CARDS.index(card),swing=num,tick=a+k,offset_ms=offset,
                       horizon_ms=c.HORIZON-offset,**target)

def collect(spec,f,doc,scores,ledger,twins,groups,arr):
    p=spec['parent']
    expected=[(card,arm) for arm,cards in spec['batches'] for card in cards]
    check(set(doc['rows'])<={card+'-'+arm for card,arm in expected},'unregistered branch')
    for card,arm in expected:
        twin=arm=='twin'
        key=card+'-'+arm
        trial=len(ledger)
        row=dict(parent=p,card=card,arm=arm,n=0,source=str((f/key).relative_to(BASE)))
        if twin:
            twins.append(row)
        else:
            ledger.append(row)
            row.update(trial=trial,known=arm in KNOWN,grid=list(GRID[arm]))
        if key not in doc['rows']:
            row.update(state='unissued',reason=doc.get('reason'))
            continue
        source=f/key
        record=source/'result.json'
        check(record.is_file(),'missing issued physical receipt '+key)
        r=read(record)
        copy=doc['rows'][key]
        check(all(copy.get(k)==r.get(k) for k in
                  ('steps','parent_sha256','clock_sha256','window','completed','success','stop','j7')),
              'branch identity '+key)
        measure=scores['rows'].get(key)
        proof=scores['pairs'].get(key)
        # A missing official secondary score does not convert the physical result
        # into a success. Keep its status and require an independent raw binding.
        if measure is not None:check(measure['receipt']==sha(record),'secondary receipt')
        elif key not in scores['errors']:raise ValueError('missing measure and error '+key)
        if proof is not None:check(proof['passed'] is not False,'failed prefix check')
        if arm!='base' and r['completed']:check(proof and proof['passed'],'missing prefix proof')
        row.update(state='observed',receipt=sha(record),steps=r['steps'],success=r['success'],
                   completed=r['completed'],stop=r['stop'],failure=r.get('failure_class'),
                   prior_score=measure is not None,paired_prefix=proof.get('passed') if proof else None,
                   actual_edits=branch_record(source,r,arm,card),clock=r['online']['sha'],
                   signals=r['clock_sha256'],feedback=r['feedback_sha256'])
        if twin:
            row.update(verified=bool(proof and proof.get('twin') and proof['passed']))
            continue
        if not r['clock_audit']['post_lifts']:
            row['state']='no_post_release_lift'
            continue
        for sample in extract(source,r,p,card,arm,trial,groups):
            for k,v in sample.items():arr[k].append(v)
            row['n']+=1
        if not row['n']:row['state']='no_observable_query'

def pack(arr):
    numeric={'trial','group','parent','swing','tick','status','valid_ticks','condition','card','known'}
    a={k:np.asarray(v,dtype=(np.int32 if k in numeric else np.int16 if k=='load_run' else np.float32))
       for k,v in arr.items()}
    n=len(a['x'])
    check(all(len(v)==n and np.isfinite(v).all() for v in a.values()),'invalid corpus')
    check(a['x'].shape==(n,65,39) and a['role'].shape==(n,4) and
          (a['role'].sum(1)==2).all() and (a['offset_ms']+a['horizon_ms']==450).all(),'shape')
    check(np.array_equal(a['known']==1,np.isin(a['condition'],[0,3])) and
          (a['action'][a['known']==0]==-1).all(),'unseen encoding mask')
    for arm,code in CODES.items():
        sel=a['condition']==list(GRID).index(arm)
        check((a['action'][sel]==code).all(),'known action')
    return a

def coverage(a):
    results={}
    for arm in GRID:
        mask=a['condition']==list(GRID).index(arm)
        good=(a['status']==1)|(a['valid_ticks']*2>=a['horizon_ms'])
        observed=good|(a['first_risk_ms']>=0)
        results[arm]=dict(n=int(mask.sum()),parents=len(set(a['parent'][mask])),
                          trials=len(set(a['trial'][mask])),known=arm in KNOWN,
                          confirmed=int((mask&(a['status']==1)).sum()),
                          censored=int((mask&(a['status']==-1)).sum()),
                          no_confirm=int((mask&(a['status']==0)).sum()),
                          risk_known=int((mask&observed).sum()),marks_known=int((mask&good).sum()))
    return results

def data(out,rev):
    plan,binding=provenance()
    qfile=JDIR/'p07j-grid/status.json'
    q=read(qfile)
    check(q['source']==JREV and q['plan_sha']==PLAN_SHA and q['done']==16 and
          not q['issues'],'wait for final J7 receipts outside worker')
    ledger=[];twins=[];parents=[];groups={};arr=defaultdict(list)
    for spec in plan['jobs']:
        f,doc,scores,evidence=parent_record(spec,q)
        parents.append(evidence)
        collect(spec,f,doc,scores,ledger,twins,groups,arr)
        put(out/'live.json',dict(at=now(),phase='verified parents',step=len(parents)))
    check(len(ledger)==128 and len(twins)==4 and [r['parent'] for r in parents]==PARENTS,'denominator')
    check(len(set(r['receipt']for r in ledger if r.get('receipt')))==
          sum('receipt'in r for r in ledger),'duplicate record')
    summary=dict(registered=128,twins_planned=4,twins_verified=sum(t.get('verified',False)for t in twins),
        states=dict(Counter(r['state']for r in ledger)),success=sum(r.get('success',False)for r in ledger),
        unissued=sum(r['state']=='unissued' for r in ledger),
        rescored_without_secondary=sum(r.get('prior_score') is False for r in ledger),
        failed_physics=sum(r.get('success') is False for r in ledger))
    if not arr:
        put(out/'coverage.json',dict(parents=parents,trials=ledger,twins=twins,summary=summary))
        raise ValueError('no scored events; keep all registered outcomes')
    a=pack(arr)
    n=len(a['x'])
    summary.update(n=n,known=int(a['known'].sum()),unencoded=int((a['known']==0).sum()),coverage=coverage(a))
    put(out/'meta.json',dict(version='J7-external-v1',at=now(),source=rev,n=n,training=binding,
        J7=JREV,plan_sha=PLAN_SHA,manifest=MANIFEST,queue_sha=sha(qfile),extractor=CORPUS_SHA,
        legs=c.LEGS,action=list(c.ACTION),conditions=list(GRID),cards=CARDS,known=CODES,
        trials=ledger,twins=twins,parents=parents,summary=summary,
        label='Same S7 extraction at +0/50/100/150ms from lift. 180N old-foot diagnostic, strictly before 40ms confirmation. Never feed future labels to net.',
        matching='Exact pre-query parent, card, lift identity, receipt clocks, body, command, GRF, load history and PD9. Twins excluded. No claim of identical latent simulator states.',
        limits='Development-domain, previously simulated rows. New J7 prefixes were not trained on. Same underlying plant family. Masked and late have no valid S7 action code and are encoded -1 for storage only.'))
    check(summary['known']>0,'no encodable examples')
    dst=out/'corpus.npz'
    np.savez_compressed(dst,**a)
    with np.load(dst,allow_pickle=False) as z:
        check(all(np.array_equal(z[k],v) for k,v in a.items()),'roundtrip')
    return dict(ok=True,simulation_steps=0,closed_loop=False,J7=JREV,
                dataset_sha=sha(dst),dataset_bytes=dst.stat().st_size,**summary)

def model(arm,seed,meta,device):
    import torch
    from p07 import force as ref
    check(arm in ARK and seed in ref.AGE,'unregistered forecaster')
    if arm in ARK[:4]:
        tag=f'final-{arm}-{seed}'
        loader=ref.load
    else:
        from p07 import comparison
        loader=comparison.load
        tag=f'compare-{arm}-{seed}'
    folder,receipt=complete(PREFIX+tag)
    f=folder/'weights.pt'
    check(receipt['checkpoint']==receipt['files']['weights.pt']==sha(f) and
          receipt['arm']==arm and receipt['seed']==seed and receipt['roundtrip'] and
          receipt['steps']==receipt['optimizer_steps']==ref.STEPS,'frozen optimizer')
    net,cfg=loader(f,'cpu')
    train=meta['training']
    check(cfg['arm']==arm and cfg['seed']==seed and cfg['selection']=='final-only' and
          cfg['steps']==ref.STEPS and cfg['corpus']['actions']==meta['action'] and
          all(train[k]==cfg['corpus'][k] for k in ('source','dataset','metadata')) and
          ref.digest(net)==receipt['weight_digest'] and net.action_on==(arm not in ('plain','role')),
          'frozen checkpoint or corpus changed')
    return net.to(device).eval(),dict(id=receipt['id'],receipt=sha(folder/'receipt.json'),
        source=receipt['source'],fit_source=cfg['source'],optimizer_steps=receipt['optimizer_steps'],
        checkpoint=receipt['checkpoint'],weight_digest=receipt['weight_digest'])

def inputs(a,ix,device,plan=None):
    import torch
    # The training path reads solely these five tensors. No parent/domain identifier.
    plan=a['action'][ix] if plan is None else plan
    check((plan>=0).all() and plan.shape==(len(ix),len(c.ACTION)),'unencoded input')
    d=dict(x=np.concatenate((a['x'][ix],a['age'][ix,:,None]/20.,a['repeat'][ix,:,None]),2),
        pd=a['pd'][ix,-1],role=a['role'][ix],action=plan,offset=a['offset_ms'][ix],
        horizon=(a['horizon_ms'][ix]/2).astype('int64'),
        valid=a['valid_ticks'][ix].astype('int64'),curve=a['pre_force_curve'][ix])
    return {k:torch.as_tensor(v,device=device) for k,v in d.items()}

def forward(net,a,ix,device,plan=None):
    # Cap the FP32 evaluation batch without changing the frozen forecast decoder.
    from p07 import force as ref
    pieces=defaultdict(list)
    for start in range(0,len(ix),64):
        idx=ix[start:start+64]
        u=None if plan is None else np.tile(np.asarray(plan,dtype=np.float32),(len(idx),1))
        result=ref.predict(net,inputs(a,idx,device,u))
        for k,v in result.items():pieces[k].append(v)
    return {k:np.concatenate(v) for k,v in pieces.items()}

def pairs(a,ix):
    good=(a['status']==1)|(a['valid_ticks']*2>=a['horizon_ms'])
    good &= (a['pre_peak']>=0)&(a['pre_impulse']>=0)
    grouped=defaultdict(list)
    for i in ix:
        if good[i]:grouped[int(a['group'][i])].append(int(i))
    result=[]
    for members in grouped.values():
        for i,j in combinations(members,2):
            check(a['condition'][i]!=a['condition'][j],'duplicate branch in group')
            check(all(np.array_equal(a[k][i],a[k][j]) for k in
                ('parent','tick','card','role','offset_ms','horizon_ms','x','pd','age','repeat')),
                'inconsistent shared prefix')
            result.append((i,j) if a['condition'][i]<a['condition'][j] else (j,i))
    return np.asarray(result,np.int64).reshape(-1,2)

def ordering(v,a,rows):
    from p07 import force as ref
    s=ref.contrasts(v,a,rows)
    if not len(rows):return s
    i,j=rows.T
    y=a['pre_peak'][i]-a['pre_peak'][j]
    h=v['peak_hat_N'][i]-v['peak_hat_N'][j]
    info=np.abs(y)>=1.
    tie=np.abs(h)<=1.e-4
    wrong=(h*y<0)&(~tie)&info
    s.update(reversed=int(wrong.sum()),ties=int((info&tie).sum()),
             right=int((info&(h*y>0)&~tie).sum()),noninformative=int((~info).sum()))
    check(s['right']+s['ties']+s['reversed']==s['informative'],'pair accounting')
    return s

def describe(v,a,ix):
    from p07 import force as ref
    overall=ref.scores(v,a,ix)
    parents={}
    for k in np.unique(a['parent'][ix]):
        sub=ix[a['parent'][ix]==k]
        parents[str(int(k))]=ref.scores(v,a,sub)
    o={}
    for k in ('risk_brier','time_mae_ms','peak_mae_N','impulse_mae_Ns','within10','curve_mae_N'):
        vals=[entry[k] for entry in parents.values() if entry[k] is not None]
        o[k]=dict(parents=len(vals),mean=ref.avg(vals))
    return dict(overall=overall,by_parent=parents,parent_mean=o,
        by_offset={str(u):ref.scores(v,a,ix[a['offset_ms'][ix]==u]) for u in c.OFFSETS},
        by_card={card:ref.scores(v,a,ix[a['card'][ix]==i]) for i,card in enumerate(CARDS)})

def assess(v,a):
    ids=np.arange(len(a['x']))
    k=ids[a['known']==1]
    sets={'common':k}
    for i,name in enumerate(GRID):
        sel=ids[a['condition']==i]
        if len(sel):sets[name]=sel
    if len(k)<len(ids):sets['unencoded_blind_to_plan']=ids[a['known']==0]
    metrics={tag:describe(v,a,ix) for tag,ix in sets.items()}
    p=pairs(a,k)
    report=dict(common=ordering(v,a,p))
    report['common_by_offset']={str(u):ordering(v,a,p[a['offset_ms'][p[:,0]]==u]) for u in c.OFFSETS}
    report['common_by_parent']={str(int(u)):ordering(v,a,p[a['parent'][p[:,0]]==u])
                               for u in np.unique(a['parent'][k])}
    return metrics,report,p

def alternative(net,a,ix,device):
    # Query two legal training actions on identical unencoded histories. Never
    # attach outcomes of a third action to these hypothetical interventions.
    v0=forward(net,a,ix,device,CODES['base'])
    v1=forward(net,a,ix,device,CODES['both'])
    deltas={k:v1[k]-v0[k] for k in ('p_confirm','p_risk','peak_hat_N','time_ms','impulse_hat_Ns')}
    summary={}
    for cond in ('masked','late'):
        hit=a['condition'][ix]==list(GRID).index(cond)
        row=dict(n=int(hit.sum()))
        if hit.any():
            row['mean_abs_difference']={k:float(np.abs(z[hit]).mean()) for k,z in deltas.items()}
            row['max_abs_difference']={k:float(np.abs(z[hit]).max()) for k,z in deltas.items()}
        summary[cond]=row
    if not net.action_on:
        check(all(float(np.abs(z).max())<=1.e-5 for z in deltas.values()),'unexpected action sensitivity')
    return summary,deltas,(None if net.action_on else v0)

def score(out,rev,arm,seed):
    import torch
    torch.set_num_threads(1)
    check(torch.cuda.is_available(),'CUDA lease required')
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    source,drec=complete(PREFIX+'external-data')
    for k in ('meta.json','corpus.npz'):
        check(sha(source/k)==drec['files'][k],'external data digest')
    meta=read(source/'meta.json')
    check(meta['J7']==JREV and meta['plan_sha']==PLAN_SHA and meta['known']==CODES and
          meta['extractor']==sha(c.__file__)==CORPUS_SHA and meta['action']==list(c.ACTION) and
          meta['conditions']==list(GRID) and meta['n']==drec['n'],'measurement schema')
    with np.load(source/'corpus.npz',allow_pickle=False) as z:
        a={k:z[k] for k in z.files}
    device='cuda'
    net,fit=model(arm,seed,meta,device)
    ki=np.flatnonzero(a['known']==1)
    ui=np.flatnonzero(a['known']==0)
    check(len(ki)>0 and (a['action'][ui]==-1).all() and len(ki)+len(ui)==meta['n'],'evaluation mask')
    put(out/'live.json',dict(at=now(),phase='common',step=1,n=len(ki)))
    v=forward(net,a,ki,device)
    action_delta={}
    ii=ki
    if len(ui):
        put(out/'live.json',dict(at=now(),phase='encoding audit',step=2,n=len(ui)))
        action_delta,delta,blind=alternative(net,a,ui,device)
        np.savez_compressed(out/'sensitivity.npz',row=ui,**delta)
        if blind is not None:
            # These networks explicitly ignore plan features; the equivalence
            # was tested above. The other five arms never score masked or late.
            ii=np.r_[ki,ui]
            v={k:np.concatenate([v[k],blind[k]]) for k in v}
    data={k:x[ii] for k,x in a.items()}
    metrics,contrasts,matched=assess(v,data)
    if arm=='independent':
        check(np.allclose(v['p_risk'],v['p_risk_redraw'],atol=2.e-5),'independent latent check')
    arrays={k:t for k,t in v.items() if k!='time_ms'}
    arrays.update(predicted_time_ms=v['time_ms'],observed_time_ms=data['time_ms'],
        row=ii,pair_rows=ii[matched],**{k:data[k] for k in ('trial','group','parent','card',
        'condition','known','swing','tick','offset_ms','horizon_ms','status','follow_ms',
        'pre_peak','pre_impulse','first_risk_ms')})
    dest=out/'predictions.npz'
    np.savez_compressed(dest,**arrays)
    with np.load(dest,allow_pickle=False) as saved:
        check(all(np.array_equal(saved[k],t) for k,t in arrays.items()),'prediction roundtrip')
    key=hashlib.sha256(ki.astype('<i8').tobytes()).hexdigest()
    pair_key=hashlib.sha256(ii[matched].astype('<i8').tobytes()).hexdigest()
    counts=dict(rows=meta['n'],common=len(ki),unencoded=len(ui),direct_scored=len(ii),
        excluded_from_direct=len(a['x'])-len(ii),common_pairs=len(matched),common_row_sha=key,
        pair_row_sha=pair_key,hard_failures=meta['summary']['failed_physics'],
        rescored_without_secondary=meta['summary']['rescored_without_secondary'],
        twins_verified=meta['summary']['twins_verified'],twins_scored=0)
    check(metrics['common']['overall']['n']==len(ki),'common mask')
    evaluation=dict(at=now(),train=fit,coverage=counts,dataset=drec['dataset_sha'],
        metrics=metrics,paired=contrasts,sensitivity=action_delta,
        comparison='All seven models share only base and both. Compare joint versus plain ONLY on common. Same SHA required for data, common row IDs and pair IDs.',
        occupancy='Rows are queries from repeated swings, two durations and arms. Use parent means, not row-level independent tests.',
        novel_conditions='Masked and late have no valid training plan. Plan-blind plain/role only: action invariance checked. Sensitivity is both-minus-base under identical history, never a label or estimate for masked/late.',
        units='N, N s, ms. Predicted and observed time fields separate. CDF uses 2 ms bins. 180 N strict pre-confirmation diagnostic only.',
        matching='pair_rows contains original external data row IDs. Valid complete marks, same physical and sensor prefix. Informative >=1 N. Predicted ties <=1e-4 N. All shared action plans are observational.',
        caveat='Offline forecast from J7 logs, no new dynamics, no online controller use or policy return. Partial physical failures retained when observable.')
    put(out/'evaluation.json',evaluation)
    put(out/'live.json',dict(at=now(),phase='complete',step=3,counts=counts))
    return dict(ok=True,arm=arm,seed=seed,model=fit,counts=counts,closed_loop=False,simulation_steps=0,
                dataset=drec['dataset_sha'],prediction_sha=sha(dest),roundtrip=True,
                summary=metrics['common']['overall'],paired=contrasts['common'],
                peak_reserved_mib=torch.cuda.max_memory_reserved()/1048576)

if __name__=='__main__':
    if sys.argv[1:]==['data']:
        run('external-data',data)
    else:
        mode,arm,num=sys.argv[1:]
        check(mode=='score' and arm in ARK and int(num) in (7661,7662,7663),'registered mode')
        run(f'external-{arm}-{num}',score,arm,int(num))
