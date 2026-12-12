"""Recompute recorded CL feedback from sensor trajectories and frozen weights.

Run locally: python -B audit_closed.py [--all]
SSH reads only settled child records. No controller, simulator or optimizer is
imported, no forward-time performance measurement is performed. Results are
written only by the local client. --all also recomputes unchanged old records.
"""
import base64,datetime,hashlib,importlib.util,json,os,subprocess,sys,traceback,zlib
from pathlib import Path
def hash_bytes(blob):return hashlib.sha256(blob).hexdigest()
def sha(p):return hash_bytes(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def check(cond,message):
    if not cond:raise ValueError(message)
def client():
    src=Path(__file__).read_bytes()
    dest=Path(__file__).with_name('反馈重建.json')
    old={}
    if dest.exists() and '--all' not in sys.argv:
        previous=read(dest)
        if previous['program_sha256']==hash_bytes(src):
            old={x['id']:x for x in previous['records'] if not x.get('error')}
    known={k:v['digest'] for k,v in old.items()}
    head="REMOTE=True\nKNOWN="+repr(known)+"\n"
    cmd="cd /root/autodl-tmp && export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 && nice -n 16 MCP-RL-p04-9b753396afa8/work/envs/d57/bin/python -B -"
    proc=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','autodl-d57',cmd],
            input=head.encode()+src,stdout=subprocess.PIPE,check=True)
    out=json.loads(zlib.decompress(base64.b64decode(proc.stdout.strip(),validate=True)))
    out['program_sha256']=hash_bytes(src)
    out['records']=[old[q['id']] if q.get('reuse') else q for q in out['records']]
    tmp=dest.with_suffix('.partial')
    tmp.write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
    tmp.replace(dest)
    print(out['cutoff'],len(out['records']),'settled records')
    for q in out['records']:
        if 'error' in q:print(q['id'],q['error']);continue
        print(q['id'],q['method'],q['ticks'],q['prediction']['max_abs'],q['gate']['eligible'],
              q['gate']['blocked_in_replay'],q['gate']['actually_vetoed'],'verified=',q['verified'])
    if any('error' in q or not q['verified'] for q in out['records']):sys.exit(1)
if not globals().get('REMOTE'):
    if __name__=='__main__':client()
    sys.exit()

import numpy as np
import torch
from scipy.spatial.transform import Rotation
torch.set_num_threads(1);torch.set_num_interop_threads(1)
BASE=Path('/root/autodl-tmp')
JOBS=BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'
WEIGHTS={}
CHANNELS=('lo','median','hi','contact_prob','sustained_prob')
def load_network(binding):
    if 'analytic' in binding:return None,dict(source=binding['analytic'])
    key=binding['id'];ticket=JOBS/(key+'.json');lease=read(ticket)
    check(lease['job']==key and lease['state']=='ended' and lease['exit_code']==0,'model ticket not closed')
    root=Path(lease['runtime']);folder=root/'work/p04'/key
    rec=read(folder/'receipt.json')
    check(rec['id']==key and rec['ok'] and rec['training_complete'] and rec['roundtrip'] and rec['evaluation_complete'],'weight receipt')
    check(rec['checkpoint']==binding['weight_sha']==sha(folder/'weights.pt'),'model weight hash')
    check(rec['source']==binding['source'] and sha(folder/'receipt.json')==binding['receipt_sha'] and
          sha(ticket)==binding['ticket_sha'],'training source identity')
    if key in WEIGHTS:return WEIGHTS[key]
    state=torch.load(folder/'weights.pt',weights_only=True,map_location='cpu')
    conf=state['config'];check(conf['method']==rec['method'] and conf['seed']==rec['seed'] and
           state['step']==rec['optimizer_steps'],'checkpoint provenance')
    medium='-MF-' in key
    name='medium_model' if medium else 'force_transformer'
    path=root/'scripts/p04'/('medium' if medium else 'transformers')/(name+'.py')
    check(sha(path)==(rec['model_sha'] if medium else rec['source_sha256'][name+'.py']),'model code drift')
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net=module.MediumForce(conf['kind']) if medium else module.ForceTransformer(rec['method'])
    net.load_state_dict(state['model'],strict=True);net.eval()
    check(all(p.device.type=='cpu' and p.dtype==torch.float32 for p in net.parameters()),'model device or precision')
    info=dict(id=key,source=rec['source'],method=rec['method'],seed=rec['seed'],checkpoint=rec['checkpoint'],
              receipt_sha=binding['receipt_sha'],code=sha(path),parameters=sum(p.numel() for p in net.parameters()))
    WEIGHTS[key]=(net,info)
    return WEIGHTS[key]

def features(raw,control_offset=-1,sensor_offset=0):
    """Frame i = joint state and gyro i, actuator target i-1. No other columns.
    The time-integrated attitude uses only gyro up to that same sensor sample.
    Offset overrides are used only for phase-error negative controls.
    """
    n=len(raw);sensor=np.clip(np.arange(n)+sensor_offset,0,n-1)
    q=raw[sensor,8:20].copy();v=raw[sensor,26:38].copy();g=raw[sensor,23:26].copy()
    u=np.zeros_like(q);index=np.arange(n)+control_offset
    valid=(index>=0)&(index<n);u[valid]=raw[index[valid],38:50]
    frames=np.concatenate((q,v,u,g),axis=1).astype(np.float32)
    # Rebuild the kinematically regularized knee estimate independently.
    q,v,u,g=[r.astype(np.float64) for r in (q,v,u,g)]
    increments=Rotation.from_rotvec(.002*(.45*g[:-1]+.55*g[1:])).as_matrix()
    axis=np.empty((n,3));r=np.eye(3);axis[0]=r[2]
    for i,z in enumerate(increments,1):
        r=r@z;axis[i]=r[2]
    hip,thigh,knee=q[:,0::3],q[:,1::3],q[:,2::3]
    s=np.sin(thigh+knee);c=np.cos(thigh+knee)
    dz=.213*s+.002*c
    J=np.stack((-.213*c+.002*s,-np.sin(hip)*dz,np.cos(hip)*dz),axis=-1)
    jz=np.einsum('ti,tki->tk',axis,J)
    torque=np.clip(60.*(u[:,2::3]-knee)-5.*v[:,2::3],-45.43,45.43)
    pd=np.maximum(0.,-jz*torque/(jz*jz+.02**2))
    pd[0]=0.
    return frames,pd

@torch.inference_mode()
def replay(raw,history,net,method,length,indices,control_offset=-1,sensor_offset=0):
    frames,pd=features(raw,control_offset,sensor_offset)
    out=np.full((len(indices),4,5),np.nan,dtype='f4')
    for j,local in enumerate(indices):
        k=int(local)+history
        check(k>=length,'incomplete sensor history')
        if net is None:
            out[j,:,1]=pd[k-length:k].mean(0)
        else:
            obs=torch.from_numpy(frames[k-length:k]).unsqueeze(0)
            proxy=torch.from_numpy(pd[k-1].astype('f4') if length==65 else np.zeros(4,'f4')).unsqueeze(0)
            q,p=net(obs,proxy)
            out[j]=torch.cat((q,p.sigmoid()),-1)[0].numpy()
    return out

def countercheck(raw,h,net,method,length,indices,expected):
    check(len(indices)>0,'empty negative control')
    # Every selected decision is recomputed from a physically truncated prefix.
    # No future rows or current state are available, and the last target is erased.
    x=raw.copy()
    unused=np.ones(x.shape[1],bool)
    for lo,hi in ((8,20),(23,26),(26,38),(38,50)):unused[lo:hi]=False
    x[:,unused]=np.nan
    check_values=[]
    for idx in indices:
        seen=x[:h+idx].copy()
        seen[-1,38:50]=np.nan
        check_values.append(replay(seen,h,net,method,length,[idx])[0])
    check_values=np.asarray(check_values)
    good=np.all((check_values==expected)|(np.isnan(check_values)&np.isnan(expected)),axis=(1,2))
    out=dict(probes=indices.tolist(),prefix_exact=int(good.sum()),n=len(indices))
    for label,u,s in [('command_one_newer',0,0),('sensor_one_newer',-1,1),('command_one_older',-2,0)]:
        shifted=replay(raw,h,net,method,length,indices,u,s)
        err=np.max(abs(shifted[:,:,1]-expected[:,:,1]),axis=1)
        out[label]=dict(changed=int((err>1.e-6).sum()),max_N=float(err.max()),mean_N=float(err.mean()))
    return out

def fp_summary(pred,stored,valid,meas):
    out={};maxval=0.
    for i,key in enumerate(CHANNELS):
        est=pred[valid,:,i].astype('f8');saved=stored[key][valid]
        if np.isnan(saved).all() and np.isnan(est).all():continue
        check(np.isfinite(saved).all() and np.isfinite(est).all(),'nonfinite saved output '+key)
        delta=np.abs(est-saved)
        maxval=max(maxval,float(delta.max(initial=0)))
        out[key]=dict(values=delta.size,different=int(np.count_nonzero(delta)),max_abs=float(delta.max(initial=0)),
                      mean_abs=float(delta.mean()),over_1e_minus6=int((delta>1.e-6).sum()))
    err=np.abs(pred[valid,:,1].astype('f8')-meas[valid])
    return dict(channels=out,max_abs=maxval,exact=all(z['different']==0 for z in out.values()),
        truth_mae_N=float(err.mean()),truth_p95_N=float(np.percentile(err,95)),foot_ticks=err.size)

def check_gate(c,gate,x,tr,raw,median,ready,weight,hold,origin,mode):
    n=len(c);idx=np.arange(n);pairs=c[:,1:3].astype(int)
    check(np.array_equal(c[:,0],idx+origin) and np.array_equal(np.rint(gate[:,0]*500),idx+origin),'gate source clock')
    check(np.array_equal(pairs,gate[:,1:3].astype(int)),'support legs')
    native=gate[:,6:].astype(bool).all(1)
    check(np.array_equal(gate[:,6:15].astype(bool).all(1),c[:,3].astype(bool)) and
          np.array_equal(gate[:,15].astype(bool),c[:,4].astype(bool)),'ready vs due clock mismatch')
    check(np.array_equal(native,c[:,5].astype(bool)),'original launch eligibility')
    ready21=np.zeros(n,bool);sustained=np.zeros(n,bool)
    if n>=21:
        ready21[20:]=np.lib.stride_tricks.sliding_window_view(ready[:n],21).all(-1)
        foot=np.lib.stride_tricks.sliding_window_view(median[:n]>=.20*weight,21,axis=0).all(-1)
        sustained[20:]=ready21[20:] & foot[np.arange(n-20)[:,None],pairs[20:]].all(1)
    veto=native&~hold[:n]&ready21&~sustained
    apply=veto&(mode in ('closed','ppo_joint'))
    launches=np.array([round(e['time_s']*500) for e in x['contacts'] if e['kind']=='liftoff_committed'],dtype=int)
    actual=np.zeros(n,bool)
    check(np.all((launches>=origin)&(launches<origin+n)),'observed launch outside gate trace')
    actual[launches-origin]=True
    differences={name:int(np.count_nonzero(c[:,col].astype(bool)!=values)) for name,col,values in
                 [('available',6,ready21),('predicted20',7,sustained),('requested',8,veto),('applied',9,apply)]}
    differences['launch']=int(np.count_nonzero(actual!=(native&~apply)))
    opportunities=[]
    for i in np.flatnonzero(native&~hold[:n]):
        pair=pairs[i]
        actual_load=None if i<21 or 10*i>len(raw) else bool((raw[10*i-201:10*i,pair]>=.2*weight).all())
        available=ready21[i]
        dense=raw[10*i-201:10*i,pair] if i>=21 else None
        observations=median[i-20:i+1,pair] if available else None
        opportunities.append(dict(tick=int(origin+i),relative_ms=int(2*i),after_release_ms=int(2*(i+origin-x['window'][1])),
            pair=pair.tolist(),threshold_N=.2*weight,
            estimated_min_N=float(observations.min()) if available else None,
            observed_min_N=float(dense.min()) if dense is not None else None,
            observed_short_samples=int((dense.min(1)<.2*weight).sum()) if dense is not None else None,
            model21=bool(ready21[i]),passed=bool(sustained[i]),raw201=actual_load,
            would_veto=bool(veto[i]),vetoed=bool(apply[i]),launched=bool(actual[i])))
    return dict(eligible=len(opportunities),blocked_in_replay=int(veto.sum()),actually_vetoed=int(apply.sum()),
        authorized_launches=int(actual.sum()),no_prediction_eligible=int((native&~hold[:n]&~ready21).sum()),
        bypassed=int((actual&~native).sum()),blocked_lifts=int((actual&hold[:n]).sum()),differences=differences,
        opportunities=opportunities)

def transfer(path,r,median,ready,hold,origin):
    f=path/'transfer.npz'
    if not f.is_file():return None
    check(sha(f)==r['transfer']['artifact_sha'],'transfer record')
    with np.load(f) as z:
        rows=z['rows'];col=str(z['fields']).split();mask=z['applied_mask']
    a={key:rows[:,i] for i,key in enumerate(col)}
    loc=a['tick'].astype(int)-origin;pair=rows[:,1:3].astype(int)
    errs=abs(median[loc[:,None],pair].astype(float)-rows[:,3:5])
    requested=.25*((a['old_i']-a['old_j'])-(a['estimate_i']-a['estimate_j']))
    delta=np.minimum(a['upper'],np.maximum(a['lower'],requested))
    delta[(a['lower']>0)|(a['upper']<0)|(abs(delta)<=1.e-12)]=0.
    return dict(references=len(rows),zero_or_missing=int((a['delta']==0).sum()),
             actual_nonzero=int(np.sum(mask&(a['delta']!=0))),
             model_mismatch=int(np.count_nonzero(errs)),max_model_error_N=float(errs.max(initial=0)),
             ineligible_age_or_hold=int(np.sum(~ready[loc]|~hold[loc])),
             raw_delta_max_error_N=float(abs(requested-a['raw_delta']).max(initial=0)),
             clipped_delta_max_error_N=float(abs(delta-a['delta']).max(initial=0)))

def mpc(path,r,median,ready,hold,origin,traj,hist):
    f=path/'direct_mpc.npz'
    if not f.is_file():return None
    check(sha(f)==r['direct_mpc']['sha256'],'MPC intervention record')
    with np.load(f) as z:row={k:z[k] for k in z.files}
    if not row:return dict(references=0,verified=True)
    idx=row['tick'].astype(int)-origin
    check(np.all(ready[idx]&hold[idx]),'MPC stale/unblocked')
    check(np.array_equal(median[idx],row['predicted']),'MPC prediction mismatch')
    # Validate the prior force available at decision time using previous controller row.
    prior=np.vstack((hist[-1:],traj[:-1]))
    check(np.array_equal(prior[idx,86:98],row['previous_wbc'].astype('f4').reshape(-1,12)),'MPC previous WBC force')
    check(np.array_equal(np.rint(row['when']*500),row['tick']),'MPC action clock')
    target=row['original_q'].copy()
    for i,q in enumerate(target):
        for k in (0,1):
            delta=row['delta'][i,k]
            cols=180+12*k+3*row['pair'][i].astype(int)+2
            check(np.array_equal(row['columns'][i,k],cols),'wrong MPC preference columns')
            if delta!=0:
                check(row['contact'][i,:k+1,row['pair'][i]].all(),'MPC contact restriction')
                gain=2.*row['force_regularization'][i]*delta
                q[cols]+=np.array([-gain,gain])
    check(np.array_equal(target,row['applied_q']),'nonlocal MPC change')
    return dict(references=len(idx),nonzero_times=int((row['delta']!=0.).any(1).sum()),
                nonzero_stage_count=int((row['delta']!=0.).sum()),first_stage_delta_max_N=np.max(abs(row['delta'][:,0])),
                first_query_tick=int(row['tick'][0]),verified=True)

@torch.inference_mode()
def policy(path,r,median,ready,origin,traj,hist,measured,root):
    f=path/'policy.json'
    if not f.is_file():return None
    doc=read(f);record=r['hybrid_rl']
    check(record['log_sha256']==sha(f) and doc['actor_inputs']==217,'policy ledger or dimensions')
    model=Path(doc['checkpoint']);check(sha(model)==doc['checkpoint_sha256'],'policy weights')
    weights=torch.load(model,map_location='cpu',weights_only=True)['actor']
    hh=hashlib.sha256()
    for k,x in weights.items():hh.update(k.encode());hh.update(x.detach().contiguous().numpy().tobytes())
    check(hh.hexdigest()==doc['actor_sha256'],'actor parameter seal')
    cfg=read(root/'experiments/terrain_memory/w62/motion/b0.json')
    check(np.array_equal(weights['active'].numpy(),cfg['active']),'action map mask')
    def decode(obs):
        v=torch.as_tensor(obs[None,:],dtype=torch.float32).asinh()
        for k in (0,2,4):
            v=torch.nn.functional.linear(v,weights[f'net.{k}.weight'],weights[f'net.{k}.bias'])
            if k<4:v=v.tanh()
        mode=int(v[0,:3].masked_fill(torch.tensor(obs[-3:]<.5),-1e9).argmax())
        raw=(v[0,3:].view(3,4)[mode]*weights['active'][mode]).numpy()
        name='hold' if mode==1 else 'transfer'
        return mode,np.asarray(cfg[name+'_center'])+np.asarray(cfg[name+'_radius'])*np.tanh(raw)
    uses_native=doc['force_mode']=='native'
    vertical=np.array([63,66,69,72])
    result=[];previous=np.vstack((hist[-1:],traj[:-1]))
    check(len(r['commits'])==len(doc['events']),'PPO command count')
    for rec,cmd in zip(doc['events'],r['commits']):
        obs=np.array(rec['obs'],dtype='f4')
        k=rec['tick']-origin
        check(0<=k<len(traj) and hash_bytes(obs.tobytes())==rec['obs_sha256'],'actor clock or observation')
        check(np.array_equal(obs[:37],traj[k,1:38]) and np.array_equal(obs[73:85],previous[k,38:50]),'actor state or last held command')
        check(np.array_equal(obs[97:109],previous[k,86:98]),'last solved force stale')
        check(np.array_equal(obs[61:73].reshape(4,3)[:,:2],traj[k,74:86].reshape(4,3)[:,:2]),'actor XY reaction replacement')
        ctrl=measured[k] if uses_native else median[k]
        check(ready[k] and np.array_equal(ctrl,rec['actor_force_z_N']) and
              np.array_equal(ctrl.astype('f4'),obs[vertical]),'vertical-force source')
        check(np.array_equal(cmd['actual_force_N'],measured[k]),'measurement mutated')
        act,a=decode(obs)
        check(act==rec['mode']==cmd['b0_mode'] and np.array_equal(a,rec['action']) and np.array_equal(a,cmd['action']),'PPO output mismatch')
        alt=obs.copy()
        alt[vertical]=median[k] if uses_native else measured[k]
        second,b=decode(alt)
        result.append(dict(tick=rec['tick'],delay_ms=2*(rec['tick']-r['window'][1]),mode=act,
                alternative_mode=second,delta_m=np.abs(a[:3]-b[:3]).max(),delta_s=abs(a[3]-b[3]),
                earliest_clock_ticks=int(np.ceil((a[3]-1e-10)*500)),alternative_clock_ticks=int(np.ceil((b[3]-1.e-10)*500)),
                vertical_delta_N=np.max(np.abs(alt[vertical]-obs[vertical]))))
    modes=sum(q['mode']!=q['alternative_mode'] for q in result)
    return dict(source=doc['force_mode'],actor_sha=doc['actor_sha256'],actions=len(result),mode_flips=modes,
        different_earliest_tick=sum(z['earliest_clock_ticks']!=z['alternative_clock_ticks'] for z in result),
        changed_in_place=sum(q['mode']!=q['alternative_mode'] or max(q['delta_m'],q['delta_s'])>1e-9 for q in result),
        largest_shift_mm=1000*max((q['delta_m'] for q in result),default=0.),
        largest_dt_ms=1000*max((q['delta_s'] for q in result),default=0.),rows=result)

def audit(folder,name,parent,source):
    path=folder/name;x=read(path/'result.json');origin=int(parent['stamp']['ticks'])
    check(x['parent_sha256']==sha(folder/'parent.json') and x['window'][0]==origin,'parent digest or clock')
    for key,file in [('clock_sha256','signals.npz'),('feedback_sha256','feedback.npz')]:
        check(x[key]==sha(path/file)==source[key],'child signal seal '+file)
    with np.load(folder/'history.npz') as z:hist=z['control']
    with np.load(folder/'approach/trajectory.npz') as z:approach=z['control']
    with np.load(path/'trajectory.npz') as z:trajectory=z['control']
    with np.load(path/'signals.npz') as z:
        tr,physical,measured,gate,ctrl,signals=[z[q] for q in ('trace','raw_fz','measured','gate','applied_ctrl','external')]
    with np.load(path/'feedback.npz') as z:
        times=z['cost_ns'][:,0].copy()
        g=z['candidates'];recorded={key:z[key] for key in CHANNELS};ready=z['ready']
    n=len(trajectory);h=len(hist)
    check(h==66 and np.array_equal(hist,approach[-h:]),'history does not match approach')
    allrows=np.vstack((hist,trajectory))
    ticks=np.arange(origin-h,origin+n)
    check(np.array_equal(np.rint(allrows[:,0]*500),ticks),'history trajectory temporal discontinuity')
    check(len(times)==n and np.array_equal(times,ticks[h:]) and np.array_equal(tr[:n,0],ticks[h:]),'controller clock drift')
    check(np.array_equal(trajectory[:len(ctrl),38:50],ctrl.astype('f4')),'different applied commands')
    check(np.array_equal(trajectory[:,76:86:3],measured[:n].astype('f4')),'force labels inconsistent')
    check(n==len(g)==len(gate) and len(physical)==x['steps'],'uncovered control observation')
    check(x['completed'] and n==x['ticks']==len(ready)==len(ctrl) and len(physical)==10*n,'not a full observation')
    hold=signals[:,0];check(np.array_equal(hold,tr[:,1].astype(bool)),'hold signal mismatch')
    meta=x['model'];mode=x['arm'];bw=parent['mass']*9.81
    out=dict(mode=mode,completed=x['completed'],ticks=n,origin=origin,history_rows=h,history_start=origin-h,
             history_end=origin-1,final_tick=origin+n-1,history_sha=sha(folder/'history.npz'),
             trajectory_sha=sha(path/'trajectory.npz'),feedback_sha=x['feedback_sha256'],source_sha=x['clock_sha256'],
             parent_sha=x['parent_sha256'],decision_foot_ticks=int(4*ready.sum()),input_parity=True)
    model_values=np.full((n,4,5),np.nan,'f4')
    if mode=='native':
        check(meta is None and not ready.any() and all(np.isnan(v).all() for v in recorded.values()),'native emits estimates')
        out.update(method='native',prediction=dict(max_abs=None,exact=True),ready=0)
    else:
        binding=meta['binding'];length=binding['history']
        method=binding.get('analytic') or binding['id'].split('-')[-2]
        check(meta['device']=='cpu' and meta['feedback_hz']==500 and
              (meta['initial_observations'],meta['origin_tick'],meta['history'],meta['first_eligible_tick'])==(h,origin,length,origin),'model origin')
        check((meta['input_lag'],meta['command_lag'])==(1,2),'undeclared lag')
        net,info=load_network(binding);period=meta['period'];delay=meta['delay_ticks']
        source_index=np.arange(0,n-delay,period,dtype=int);arrival=source_index+delay
        check(np.array_equal(arrival,np.flatnonzero(ready)),'fresh output timing')
        model_values[arrival]=replay(allrows,h,net,method,length,source_index)
        reconstructed=fp_summary(model_values,recorded,ready,measured[:n])
        reconstructed['recomputed_median_sha256']=hash_bytes(model_values[ready,:,1].copy().tobytes())
        reconstructed['recorded_median_sha256']=hash_bytes(recorded['median'][ready].astype('f4').tobytes())
        obs,prior=features(allrows)
        reconstructed['input_rows_sha256']=hash_bytes(obs[:-1].tobytes())
        if x.get('feedback_input'):
            doc=x['feedback_input'];check(doc['history']==length and doc['verified']==n,'recorded observation shape')
            check(doc['newest_observation_offset']==-1 and doc['newest_command_offset']==-2,'variant lag mismatch')
            # Hash the ordered input windows as the original consumer observed them.
            snap=hashlib.sha256()
            for j in range(h,h+n):snap.update(obs[j-length:j].tobytes())
            prior_arg=prior[h-1:h+n-1].astype('f4') if length==65 else np.zeros((n,4),'f4')
            reconstructed['direct_history_digest']=snap.hexdigest()==doc['input_sha']
            reconstructed['direct_pd_digest']=hash_bytes(prior_arg.tobytes())==doc['pd_sha']
            check(reconstructed['direct_history_digest'] and reconstructed['direct_pd_digest'],'actual model input hash mismatch')
        selected=np.unique(np.r_[np.linspace(0,len(arrival)-1,16,dtype=int),np.searchsorted(arrival,
                    [0,1,19,20,21,64,65,x['window'][1]-origin])])
        selected=selected[selected<len(arrival)]
        challenge=countercheck(allrows,h,net,method,length,source_index[selected],model_values[arrival[selected]])
        out.update(method=method,weight=info,prediction=reconstructed,negative_controls=challenge,ready=len(arrival),
          source_clock=dict(period=period,delay=delay,
          obs_first=[origin-length,origin-1],target_first=[origin-length-1,origin-2],
          obs_last=[origin+int(source_index[-1])-length,origin+int(source_index[-1])-1],
          target_last=[origin+int(source_index[-1])-length-1,origin+int(source_index[-1])-2],
          rotation_integrator_start=origin-h if length==65 or net is None else None))
    out['gate']=check_gate(g,gate,x,tr,physical,model_values[:,:,1],ready,bw,hold,origin,mode)
    out['transfer']=transfer(path,x,model_values[:,:,1],ready,hold,origin)
    out['mpc']=mpc(path,x,model_values[:,:,1],ready,hold,origin,trajectory,hist)
    out['policy']=policy(path,x,model_values[:,:,1],ready,origin,trajectory,hist,measured,folder.parents[2])
    out['verified']=bool(out['prediction']['exact'] and not any(out['gate']['differences'].values())
            and not out['gate']['bypassed'] and (mode=='native' or challenge['prefix_exact']==challenge['n'])
            and not out['gate']['blocked_lifts']
            and (not out['transfer'] or (not out['transfer']['model_mismatch'] and not out['transfer']['ineligible_age_or_hold'])))
    if mode=='shadow':
        ref=Path(parent['spec'].get('reference') or folder)/(x['duration']+'-native')
        with np.load(ref/'trajectory.npz') as z:out['shadow_matches_native_state']=bool(np.array_equal(trajectory[:,:-1],z['control'][:,:-1]))
        with np.load(ref/'signals.npz') as z:
            out['shadow_matches_native_actions']=bool(np.array_equal(ctrl,z['applied_ctrl']))
            out['shadow_matches_native_fz']=bool(np.array_equal(physical,z['raw_fz']))
        out['verified'] &= all(v for k,v in out.items() if k.startswith('shadow_matches_native'))
    return out

def main():
    out=dict(cutoff=now(),jobs=[],records=[])
    for ticket in sorted(JOBS.glob('P04-dev-CL*.json')):
        claim=read(ticket);job=claim['job'];root=Path(claim['runtime']);folder=root/'work/p04'/job
        if job.startswith('P04-dev-CLshadow-'):continue
        f=folder/'status.json';status=read(f) if f.is_file() else {}
        info=dict(job=job,revision=root.name,lease=claim['state'],state=status.get('status'),sealed=len(status.get('rows',{})),
                  active=status.get('active'),source_files={k.name:sha(k) for k in (root/'scripts/p04').glob('closed*.py')})
        out['jobs'].append(info)
        if not (folder/'history.npz').exists() or not (folder/'parent.json').exists():continue
        for name,source in status.get('rows',{}).items():
            f=folder/name
            if not all((f/q).exists() for q in ('feedback.npz','trajectory.npz','result.json','signals.npz')):continue
            if not source.get('completed'):
                info.setdefault('incomplete',[]).append(name);continue
            row=dict(id=job+'/'+name,folder=str(f),job=job,cutoff=now())
            out['records'].append(row)
            try:
                dig=hashlib.sha256()
                for file in (folder/'parent.json',folder/'history.npz',f/'trajectory.npz',f/'result.json',f/'signals.npz',f/'feedback.npz'):
                    dig.update(sha(file).encode())
                row['digest']=dig.hexdigest()
                if KNOWN.get(row['id'])==row['digest']:row['reuse']=True;continue
                row.update(audit(folder,name,read(folder/'parent.json'),source))
            except Exception:row['error']=traceback.format_exc()
    out['finished']=now()
    blob=json.dumps(out,allow_nan=False,default=lambda x:x.tolist(),separators=(',',':')).encode()
    print(base64.b64encode(zlib.compress(blob,5)).decode())
main()
