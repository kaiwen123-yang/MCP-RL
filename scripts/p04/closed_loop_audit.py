"""Read-only CL-00 provenance and closed-loop timing audit. Writes JSON to stdout only.

python -B scripts/p04/closed_loop_audit.py
An optional --weights under a W61 CPU lease verifies every archived output against the student.
No training, controller, simulator, or timing benchmark is invoked.
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
from pathlib import Path
import hashlib,json,sys
import numpy as np

BASE=Path('/root/autodl-tmp')
JOBS=BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'
SHA='5305f2ef2443b640531373a183427345fb3d695ce1ec3c8e1b8eba4cc759c2c1'
FIELDS=('time','mapped_u','q_joint','v_joint','force','redistributed_force_target','w59_requested_wbc_force',
        'mpc_force','tau_start','plan_call')
CHANNELS=('lo','median','hi','contact_prob','sustained_prob')


def require(value,why):
    if not value:
        raise ValueError(why)


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def arrays(path,keys):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in keys}


def branch(ticket,arm):
    name='P04-dev-'+ticket
    f=JOBS/(name+'.json')
    lease=read(f)
    require(lease['state']=='ended' and lease['exit_code']==0 and lease['job']==name,'ticket')
    root=Path(lease['runtime'])/'work/p04'/name
    path=root/('short_brake-'+arm)
    status=read(root/'result.json')
    d=read(path/'result.json')
    require(status['id']==name and status['status']=='complete' and d['completed'] and
            d['parent_sha256']==sha(root/'parent.json') and d['arm']==arm,'branch closure')
    require(d['clock_sha256']==sha(path/'signals.npz') and d['feedback_sha256']==sha(path/'feedback.npz')
            and d['clock_sha256']==status['rows'][path.name]['clock_sha256'],'closed telemetry')
    fb=arrays(path/'feedback.npz',(*CHANNELS,'ready'))
    s=arrays(path/'signals.npz',('applied_ctrl','measured','raw_fz','external','schedule','omega'))
    rows=arrays(path/'trajectory.npz',['control'])['control']
    pre=arrays(root/'history.npz',['control'])['control']
    files=sorted((path/'w55-f').glob('control-*.npz'))
    parts=[arrays(k,FIELDS) for k in files]
    w={k:np.concatenate([v[k] for v in parts]) for k in FIELDS}
    a,b=d['window']
    clock=np.arange(a,a+len(rows))
    require((a,b)==(1712,1962) and len(pre)==66 and len(rows)==2250 and len(s['raw_fz'])==10*len(rows)
            and np.array_equal(np.rint(w['time']*500),clock)
            and np.array_equal(np.rint(rows[:,0]*500),clock)
            and np.array_equal(np.rint(pre[:,0]*500),np.arange(a-66,a)),'trajectory clocks')
    require(np.array_equal(w['mapped_u'],s['applied_ctrl']),'native d.ctrl readback')
    for key,ref in [('mapped_u',rows[:,38:50]),('q_joint',rows[:,8:20]),('v_joint',rows[:,26:38])]:
        require(np.array_equal(w[key].astype('f'),ref),key+' FP32 mapping')
    require(np.array_equal(s['omega'].astype('f'),rows[:,23:26]),'body gyro convention')
    if arm!='native':
        require(fb['ready'].all() and all(np.isfinite(fb[k]).all() for k in CHANNELS),'student outputs')
        model=d['model']
        require(model['binding']['weight_sha']==SHA and model['history']==65 and model['origin_tick']==a
                and model['input_lag']==1 and model['command_lag']==2 and model['initial_observations']==66
                and model['period']==1 and model['delay_ticks']==0,'student input clock')
    if arm=='shadow':
        require(status['checks'][path.name]['passed'],'recorded shadow parity')
    proof=dict(job=name,path=str(path),ticket_sha=sha(f),result_sha=sha(path/'result.json'),
               clock_sha=d['clock_sha256'],feedback_sha=d['feedback_sha256'],trajectory_sha=sha(path/'trajectory.npz'),
               history_sha=sha(root/'history.npz'),control_chunks={p.name:sha(p) for p in files})
    return dict(path=path,doc=d,proof=proof,stamp=read(root/'parent.json')['stamp'],
                fb=fb,signal=s,control=w,rows=rows,pre=pre)


def first(x,y,origin=1712,substep=False):
    require(x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(),'comparison coverage')
    err=abs(x.astype(float)-y.astype(float)).reshape(len(x),-1)
    peak=err.max(1)
    indices=np.flatnonzero(peak>0.)
    if not len(indices):
        return dict(index=None,maximum=0.)
    i=int(indices[0])
    j=int(err[i].argmax())
    return dict(index=i,tick=origin+i//10 if substep else origin+i,
                ms_from_hold=.2*(i+1) if substep else 2*i,component=j,first_inf=float(peak[i]),
                maximum=float(peak.max()),differing_rows=len(indices))


def recheck_model(data,net,sensor_history):
    import torch
    a=np.vstack((data['pre'][:,:50],data['rows'][:,:50]))
    x,pd,_=sensor_history(a[:,8:20],a[:,26:38],a[:,38:50],a[:,23:26])
    actual=np.stack([data['fb'][k] for k in CHANNELS],axis=2)
    pred=np.empty_like(actual)
    with torch.inference_mode():
        for j,k in enumerate(range(66,len(x))):
            q,l=net(torch.from_numpy(x[None,k-65:k]),torch.from_numpy(pd[None,k]))
            pred[j]=torch.cat((q,l.sigmoid()),dim=2)[0].numpy()
    delta=abs(actual-pred)
    return dict(ticks=len(pred),exact_values=int((delta==0.).sum()),total_values=int(pred.size),
                max_force_error_N=float(delta[:,:,:3].max()),max_probability_error=float(delta[:,:,3:].max()))


def run(weights=False):
    x=branch('CLtransferR-00','learned_transfer')
    y=branch('CLshadowR-00','shadow')
    n=branch('CLshadowR-00','native')
    require(x['stamp']==y['stamp']==n['stamp'] and np.array_equal(x['pre'][:,:-1],y['pre'][:,:-1]),
            'different initial histories')
    require(np.array_equal(n['rows'][:,:-1],y['rows'][:,:-1]) and
            all(np.array_equal(n['signal'][k],v) for k,v in y['signal'].items()),'shadow perturbed plant')
    require(np.array_equal(x['signal']['external'],y['signal']['external']),'different commands')
    changes={}
    for group,keys in [('control',FIELDS[1:]),('signal',('applied_ctrl','measured','raw_fz','omega','schedule')),
                       ('fb',CHANNELS)]:
        for key in keys:
            changes[key]=first(x[group][key],y[group][key],substep=(key=='raw_fz'))
    for key,ix in dict(redistributed_force_target=1,force=1,applied_ctrl=1,mapped_u=1,raw_fz=10,
                       q_joint=2,v_joint=2,measured=2,median=3,mpc_force=8).items():
        require(changes[key]['index']==ix,'changed first tick '+key)
    transfer=x['path']/'transfer.npz'
    require(sha(transfer)==x['doc']['transfer']['artifact_sha'],'force transfer binding')
    tr=arrays(transfer,['rows','mapped','applied_mask','fields'])
    require(str(tr['fields'])=='tick i j estimate_i estimate_j old_i old_j raw_delta lower upper delta '
           'new_i new_j gradient_i gradient_j solved_i solved_j measured_i measured_j','transfer schema')
    r=tr['rows']
    u=r[:,0].astype(int)-1712
    ij=r[:,1:3].astype(int)
    require(len(r)==249 and tr['applied_mask'].all() and np.array_equal(u,np.arange(1,250)) and
            np.array_equal(tr['mapped'],x['signal']['applied_ctrl'][u]),'correction readback')
    pred=x['fb']['median'][u[:,None],ij]
    shadow=y['fb']['median'][u[:,None],ij]
    old,new=r[:,5:7],r[:,11:13]
    coeff=-2.*read(x['path']/'w55-f/manifest.json')['config']['wbc']['force_weight']
    delta=.25*((old[:,0]-old[:,1])-(pred[:,0]-pred[:,1]))
    require(np.array_equal(pred,r[:,3:5]) and np.allclose(delta,r[:,7],atol=1.e-12,rtol=0.) and
            np.array_equal(np.clip(delta,r[:,8],r[:,9]),r[:,10]) and
            np.allclose(new-old,r[:,10,None]*np.array([1.,-1.]),atol=1.e-12,rtol=0.) and
            np.allclose(r[:,13:15],coeff*new,atol=1.e-11,rtol=0.) and
            np.array_equal(x['control']['redistributed_force_target'][u[:,None],ij,2],new) and
            np.array_equal(x['control']['force'][u[:,None],ij,2],r[:,15:17]),'feedback consumer')
    # Hold the learned branch's pre-feedback request and bounds fixed. Substitute only the
    # shadow median for this algebraic comparison. Never run a new controller or a solver.
    fixed=np.clip(.25*((old[:,0]-old[:,1])-(shadow[:,0]-shadow[:,1])),r[:,8],r[:,9])
    effect=r[:,10]-fixed
    i=int(np.flatnonzero(abs(effect)>1.e-12)[0])
    require(u[i]==3,'timing of first returned force feedback')
    loop=dict(first_tick=int(r[i,0]),source_obs_tick=int(r[i,0]-1),source_cmd_tick=int(r[i,0]-2),
              support=ij[i].tolist(),learned_estimate_N=pred[i].tolist(),shadow_estimate_N=shadow[i].tolist(),
              before_N=old[i].tolist(),actual_delta_N=float(r[i,10]),shadow_substituted_delta_N=float(fixed[i]),
              feedback_contribution_N=float(effect[i]),gradient_contribution=float(coeff*effect[i]),
              changed_of_249=int((abs(effect)>1.e-12).sum()),max_abs_contribution_N=float(abs(effect).max()))
    first_correction=dict(tick=int(r[0,0]),pair=ij[0].tolist(),estimate_N=pred[0].tolist(),
                          before_N=old[0].tolist(),after_N=new[0].tolist(),delta_N=float(r[0,10]),
                          gradient_change=(coeff*(new[0]-old[0])).tolist())
    result=dict(source=[v['proof'] for v in (x,y,n)],weights_sha=SHA,shadow_parity=True,origin=1712,
                first_correction=first_correction,first_differences=changes,first_feedback_return=loop,
                applied_corrections=len(r),clock='2 ms decisions. raw_fz index i is the endpoint at 0.2*(i+1) ms.',
                outcomes={label:{k:v['doc'][k] for k in ('success','first_lift_ms','post_lifts','directed_progress_m')}
                          for label,v in [('student_transfer',x),('same_student_observation_only',y)]},
                scope='One short hold on parent 00. Student directly changes WBC targets then subsequent MPC '
                      'receives changed state. The fixed-target algebra isolates one input path, not a new rollout. '
                      'Command, encoder and gyro inputs can change together. No efficacy or real-time claim.')
    if weights:
        require(os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0','weight replay requires W61')
        from p04.closed_force import load,torch
        from force_data import sensor_history
        torch.set_num_threads(1)
        net,pin=load('student',7651)
        require(pin['weight_sha']==SHA,'checkpoint changed')
        result['weight_replay']={label:recheck_model(row,net,sensor_history) for label,row in [('transfer',x),('shadow',y)]}
    return result


if __name__=='__main__':
    print(json.dumps(run('--weights' in sys.argv),allow_nan=False))
