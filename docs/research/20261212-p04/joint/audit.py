"""Read D57 closed native jobs, check the action path, return only a compact report.
No physical, MPC, WBC or learning step is launched. Run locally via python audit.py."""
from pathlib import Path
import os,json,sys,subprocess as sp,datetime as dt,hashlib
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def now():return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds')
def first(x):
    ids=np.flatnonzero(x);return int(ids[0]) if len(ids) else None
def delta(x,y,period=2.,offset=0.,eps=1e-9):
    n=min(len(x),len(y))
    if not n:return dict(n=0)
    err=np.abs(x[:n].astype(float)-y[:n].astype(float)).reshape(n,-1).max(1)
    assert np.isfinite(err).all()
    k=first(err>eps)
    return dict(n=n,exact=bool(np.array_equal(x[:n],y[:n])),first_ms=round(offset+k*period,4) if k is not None else None,
        first_idx=k,max=float(err.max()),n_changed=int((err>eps).sum()))
def packets(d):
    fs=sorted((d/'w55-f').glob('control-*.npz'))
    chunks=[]
    for p in fs:
        with np.load(p,allow_pickle=False) as z:
            chunks.append([z[k] for k in ('time','mpc_force','force','mapped_u','qacc')])
    if not chunks:return {}
    return dict(zip(('time','mpc_force','force','mapped_u','qacc'),map(np.concatenate,zip(*chunks))))

def actor_check(d,meta,facts,x,median,raw_obs):
    import torch
    import torch.nn.functional as fun
    torch.set_num_threads(1)
    weight=Path(meta['checkpoint'])
    assert sha(weight)==meta['checkpoint_sha256']
    cfg=read(d.parents[3]/'experiments/terrain_memory/w62/motion/b0.json')
    assert sha(d/'consumption.json')==x['consumption_sha256']
    assert sha(d/'policy.json')==x['hybrid_rl']['log_sha256']
    ledger=read(d/'consumption.json');commits=ledger['commits']
    w=torch.load(weight,map_location='cpu',weights_only=True)
    assert w['used']==8192 and w['actor_sha']==meta['actor_sha256']
    net=w['actor'];all_rows=[]
    def policy(obs):
        y=torch.asinh(torch.tensor(obs[None,:],dtype=torch.float32))
        for i in (0,2,4):
            y=fun.linear(y,net['net.%d.weight'%i],net['net.%d.bias'%i])
            if i<4:y=torch.tanh(y)
        lp=y[0,:3].masked_fill(torch.tensor(obs[-3:]<.5),-1e9)
        mode=int(lp.argmax()); raw=y[0,3:].reshape(3,4)[mode].numpy()*net['active'][mode].numpy()
        kind='hold' if mode==1 else 'transfer'
        a=np.asarray(cfg[kind+'_center'])+np.asarray(cfg[kind+'_radius'])*np.tanh(raw)
        return mode,a
    assert len(meta['events'])==len(commits)==len(x['commits'])
    cols=[63,66,69,72]
    for event,commit,dec in zip(meta['events'],commits,x['commits']):
        tick=event['tick'];i=tick-x['window'][0];obs=np.array(event['obs'],dtype=np.float32)
        assert i>=x['window'][1]-x['window'][0] and event['commit_id']==commit['id']==dec['commit_id']
        actual=np.array(event['action']);mode,action=policy(obs)
        assert event['obs_sha256']==hashlib.sha256(obs.tobytes()).hexdigest()
        assert commit['issued']==tick and event['mode']==mode==commit['mode']
        assert np.max(abs(actual-action))<1e-7 and np.array_equal(actual,commit['action']) and np.array_equal(actual,dec['action'])
        target=raw_obs[i] if meta['force_mode']=='native' else median[i]
        assert np.array_equal(obs[cols],target.astype('f'))
        alt=obs.copy();alt[cols]=raw_obs[i]
        alt_mode,alt_cmd=policy(alt)
        all_rows.append(dict(ms_from_release=2*(tick-x['window'][1]),mode=mode,commit=commit['id'],
            actual_cmd=actual.tolist(),applied_lift=commit['lift'],same_state_force_delta_N=float(abs(obs[cols]-alt[cols]).max()),
            option_changed=alt_mode!=mode,delta_with_truth=abs(alt_cmd-action).tolist(),
            replay_error=float(abs(action-actual).max()),alternate_mode=alt_mode))
    facts['actor']=dict(method=meta['method'],seed=meta['seed'],force=meta['force_mode'],weight=meta['checkpoint_sha256'],
        decisions=len(all_rows),executed=sum(q['applied_lift']is not None for q in all_rows),option_changes=sum(q['option_changed']for q in all_rows),
        changed_proposals=sum(q['option_changed']or max(q['delta_with_truth'])>1e-9 for q in all_rows),
        max_force_delta_N=max((q['same_state_force_delta_N']for q in all_rows),default=0.),
        max_replay_delta=max((q['replay_error']for q in all_rows),default=0.),
        events=all_rows)

def branch(d):
    x=read(d/'result.json')
    for file,k in [('signals.npz','clock_sha256'),('feedback.npz','feedback_sha256')]:
        assert sha(d/file)==x[k], (d,file)
    with np.load(d/'signals.npz') as a:
        raw=a['raw_fz'];u=a['applied_ctrl'];sig=a['external'];raw_obs=a['measured'];gate=a['gate'];tr=a['trace']
    with np.load(d/'feedback.npz') as a:
        y=a['median'];ready=a['ready'];cand=a['candidates']
    with np.load(d/'trajectory.npz')as a:r=a['control']
    n=len(r);w=packets(d)
    if x['completed']:
        assert n==len(u)==len(sig)==len(gate)==len(cand)==len(y) and len(raw)==10*n
        assert np.array_equal(r[:,38:50],u.astype(r.dtype))
    k=min(n,len(u),len(w.get('mapped_u',[])))
    gap=float(abs(w['mapped_u'][:k]-u[:k]).max()) if k else None
    if x['completed']:assert k==n and gap<1e-9
    facts={q:x.get(q) for q in ('arm','duration','steps','ticks','completed','success','stop','safety_complete','restart',
        'first_lift_ms','first_recommit_ms','net_progress_m','directed_progress_m','post_lifts','work_J','slip_m','peak_force_N',
        'pair_ok','post_release_bound','hold_violation','native_authorizations','would_veto','vetoed','actual_launches','input_margin_rad')}
    facts.update(path=str(d),source=sha(d/'result.json'),command_ticks=k,applied_max_error=gap,
        native_samples=len(raw),model_ticks=int(ready.sum()),controller_rows=x['hard']['rows'] if x.get('hard')else 0,
        controller_violations=x['hard']['bad_ticks'] if x.get('hard')else None)
    stamp=read(d.parent/'parent.json')['stamp']
    if (d/'policy.json').exists():
        obj=read(d/'policy.json');facts['policy_file']=sha(d/'policy.json')
        actor_check(d,obj,facts,x,y,raw_obs)
    if x.get('model'):facts['binding']=x['model'].get('binding',{})
    if x.get('transfer'):
        t=x['transfer']
        assert t['artifact_sha']==sha(d/'transfer.npz')
        with np.load(d/'transfer.npz') as a:
            m=a['rows'];mask=a['applied_mask'];mapped=a['mapped'];cols=str(a['fields']).split()
        def col(k):return m[:,cols.index(k)]
        ix=col('tick').astype(int)-x['window'][0]
        assert np.all(ix>=0) and np.array_equal(mapped[mask],u[ix[mask]])
        net=(col('new_i')+col('new_j'))-(col('old_i')+col('old_j'))
        nz=(abs(col('delta'))>1e-9)&mask
        facts['transfer']=dict(n=len(m),applied=int(mask.sum()),active=int(nz.sum()),
            first_ms=int(2*ix[nz][0]) if nz.any() else None,
            max_sum_error=float(np.max(abs(net),initial=0.)),max_adjustment_N=float(np.max(abs(col('delta')),initial=0.)))
    if len(cand):
        assert not np.any((cand[:,9]>0)&(cand[:,5]==0))
        facts['gated_ticks']=int(np.sum(cand[:,9]))
    a=dict(plant=r[:,1:38],sensor=np.column_stack((r[:,8:20],r[:,26:38],r[:,23:26])),u=u,raw_fz=raw,
           external=sig,measured=tr,mpc=w.get('mpc_force',[]),wbc=w.get('force',[]),qacc=w.get('qacc',[]),estimate=y[ready])
    return dict(facts=facts,stamp=stamp,values=a)
def compare(a,b):
    assert a['stamp']==b['stamp']
    fields={}
    for k,u in a['values'].items():
        y=b['values'][k]
        if len(u) and len(y):
            fields[k]=delta(u,y,.2,.2) if k=='raw_fz' else delta(u,y)
    assert fields['external']['exact']
    first_u=fields['u'].get('first_idx');sensor=fields['sensor'].get('first_idx')
    return dict(first=a['facts']['arm'],second=b['facts']['arm'],source_equal=True,fields=fields,
      first_u_ms=None if first_u is None else first_u*2,
      first_sensed_response_ms=None if sensor is None else sensor*2,
      earliest_received_change_ms=None if sensor is None and first_u is None else 2*min([t for t in [None if sensor is None else sensor+1,None if first_u is None else first_u+2]if t is not None]))
def server_report():
    home=Path('/root/autodl-tmp');jobs=home/'MCP-RL-w61-joint/work/w61/pool/jobs'
    cache={};out=dict(at=now(),jobs={},pairs={},errors=[],new_simulations=0)
    dirs={}
    for f in sorted(jobs.glob('P04-dev-*.json')):
        q=read(f);name=f.stem
        if not any(a in name for a in ('-CL','-Hybrid','-Joint','-JRL','-RLjoint')):continue
        d=Path(q['runtime'])/'work/p04'/name
        v=read(d/'status.json') if (d/'status.json').is_file() else {}
        row=out['jobs'][name]=dict(state=q['state'],source=d.parents[2].name,rc=q.get('exit_code'),status=v.get('status'),
                                     active=v.get('active'),branches={},lease_sha=sha(f))
        if (d/'parent.json').exists():
            for p in d.glob('*/result.json'):
                if (p.parent/'feedback.npz').is_file():
                    try:
                        result=branch(p.parent)
                        row['branches'][p.parent.name]=result['facts']
                        cache[(name,p.parent.name)]=result
                    except Exception as e:
                        out['errors'].append([name,p.parent.name,repr(e)])
    for (k,key),bb in cache.items():
        options=[]
        for (t,h),a in cache.items():
            if (k,key)==(t,h) or bb['stamp']!=a['stamp'] or bb['facts']['duration']!=a['facts']['duration']:continue
            if (a['facts']['arm'],bb['facts']['arm']) in [('mpc_pd9','mpc_student'),('ppo_native','ppo_student'),('ppo_pd9','ppo_student'),('ppo_pd9_prep','ppo_student_prep'),('ppo_student','ppo_student_prep'),('fixed_pd9_prep','fixed_student_prep'),('fixed_pd9_prep','ppo_pd9_prep'),('fixed_student_prep','ppo_student_prep'),('ppo_student_prep','ppo_joint'),('learned_transfer','ppo_student_prep'),('analytic_transfer','ppo_pd9_prep')] or a['facts']['arm']=='native' or (a['facts']['arm']=='analytic_transfer' and bb['facts']['arm']=='learned_transfer') or (a['facts']['arm']=='shadow' and bb['facts']['arm']=='closed' and a['facts'].get('binding')==bb['facts'].get('binding')):
                options.append((t,h,a))
        for t,h,a in options:
            try:out['pairs'][t+'/'+h+' vs '+k+'/'+key]=compare(a,bb)
            except Exception as e:out['errors'].append([t,k,repr(e)])
    return out
if globals().get('IN_D57'):
    import numpy as np
    print(json.dumps(server_report(),allow_nan=False))
elif __name__=='__main__':
    source=Path(__file__).read_bytes()
    cmd="cd /root/autodl-tmp; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' CODEX_HOOK=0; nice -n 16 MCP-RL-p04-76a3a91cf84f/work/envs/d57/bin/python -B -"
    y=json.loads(sp.check_output(['ssh','-o','BatchMode=yes','autodl-d57',cmd],input=b'IN_D57=True\n'+source))
    y.update(script_sha=hashlib.sha256(source).hexdigest())
    Path(__file__).with_name('联合执行证据.json').write_text(json.dumps(y,indent=1,ensure_ascii=False)+'\n',encoding='utf8')
    print(y['at'],len(y['jobs']),len(y['pairs']),'errors',y['errors'][:3])
    for k,v in y['jobs'].items():
        print(k,v['state'],v['status'],[(b,x['success'],x.get('actual_launches'),x.get('vetoed')) for b,x in v['branches'].items()])
