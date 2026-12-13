"""PC read-only reconstruction of two completed normal-braking records.
No physics and no resubmission. Preserve missing exact end positions and official task stamps.
"""
import subprocess,json
from pathlib import Path
DEST=Path(__file__).resolve().parents[3]/'results/terrain_memory/p06j/impact'
REMOTE=r"""
from pathlib import Path
import numpy as np,json,mujoco
from p06j.impact import design as d,landing
from p06j.impact.metrics import profile
from p06j.audit import contacts
from p04 import closed_native as cl,closed_domain_audit as da,closed_audit as ca
from p04.native_review import sha,read,packet
from w63.next.execution_gate import hard_rows

def recover(i):
    d.validate(i)
    folder=d.PREV/f'P04-dev-J6I-{i:02d}';f=folder/'short_brake-normal'
    base=d.ANCHORS[i]/'short_brake-later'
    prior=profile(base)
    assert read(folder/'parent.json')['stamp']==read(base.parent/'parent.json')['stamp']
    xml=Path('/root/autodl-tmp/MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12')/read(f/'identity.json')['reference']/'model/G1-project-go2.xml'
    assert sha(xml)==read(folder/'initial.json')['xml_sha256']
    model=mujoco.MjModel.from_xml_path(str(xml))
    data=read(f/'raw-result.json');a,b=data['window'];off=10*(b-a)
    assert data['completed'] and data['steps']==22500 and data['ticks']==2250 and not data['stop']
    with np.load(f/'signals.npz') as z:raw=z['raw_fz'];mask=z['material_soft'];ctrl=z['applied_ctrl'];tr=z['trace'];measured=z['measured']
    with np.load(f/'trajectory.npz') as z:plant=z['control']
    hard=hard_rows(f,model)
    assert hard['bad_ticks']==0 and hard['samples']==len(ctrl)==2250
    box=model.actuator_ctrlrange
    margin=float(np.minimum(ctrl-box[:,0],box[:,1]-ctrl).min())
    assert np.array_equal(ctrl.astype('f4'),plant[:,38:50])
    mat,=packet(f,'material-*.npz',['foot'])
    act,=packet(f,'actuation-*.npz',['signal'])
    assert np.array_equal(raw.astype('f4'),act[:,27:37:3]) and len(raw)==len(mat)==len(act)==22500
    with np.load(f/'feedback.npz')as fb:
        data['hybrid_rl']={'log_sha256':sha(f/'policy.json')}
        policy,_=ca.verify_policy(f,data,fb,measured,plant,True)
    cfg=read(f/'w55-f/manifest.json')['config']['wbc']
    ts,p,v,acc,mode,obs,vel,cmd=packet(f/'w55-f','control-*.npz',
               'time feet_position_reference feet_velocity_reference feet_acceleration_reference mode observed_contact foot_velocity mapped_u'.split())
    assert np.array_equal(cmd,ctrl)
    lifts=[e for e in data['contacts'] if e['kind']=='liftoff_committed']
    assert all(ca.TICK(e['time_s'])>=b and e['commit_id'] is not None for e in lifts)
    assert all(ca.TICK(e['t'])>=b for e in data['commits'])
    events=contacts(data,raw,read(folder/'parent.json')['mass'])
    assert all(z['confirmed_ms'] is not None for z in events[:4])
    # A quintic swing has quartic velocity. Reconstruct its derivative directly
    # from the logged falling-phase velocity, then add the two native feedback terms.
    bottom=mat[::10,6:18].reshape(-1,4,3)
    radii=np.array([model.geom(j).size[0] for j in range(model.ngeom) if model.geom(j).type[0]==mujoco.mjtGeom.mjGEOM_SPHERE])
    assert np.any(radii==.022)
    edits=[];errors=[];fiterr=[]
    for s in read(f/'b0-swings.json'):
        lift=ca.TICK(s['time_s']);j=s['leg']
        if lift<b or sum(ca.TICK(x['time_s'])<=lift for x in lifts)<5:continue
        idx=np.arange(lift-a+51,min(len(ts),lift-a+100));idx=idx[mode[idx,j]==0]
        if len(idx)<6:continue
        t=ts[idx]-s['time_s']-.1
        poly=np.polynomial.Polynomial.fit(t,v[idx,j,2],4)
        fiterr.append(float(abs(poly(t)-v[idx,j,2]).max()))
        for k,az in zip(idx,poly.deriv()(t)):
            if obs[k,j] or mask[k*10,j]:continue
            h=bottom[k,j,2]
            original=az+cfg['swing_kp']*(p[k,j,2]-(h+.022))+cfg['swing_kd']*(v[k,j,2]-vel[k,j,2])
            delta=landing.correction(h,vel[k,j,2],np.zeros(2),original,True,False)[2]
            errors.append(abs(acc[k,j,2]-original-delta))
            if delta>0:edits.append((int(k),int(j),float(delta)))
    assert edits and max(errors)<1e-8 and max(fiterr)<1e-9
    k0=edits[0][0]
    paired=cl.compare(base,f,k0)
    assert paired['passed']
    with np.load(base/'signals.npz')as z:
        assert np.array_equal(raw[:10*k0],z['raw_fz'][:10*k0])
        common_progress=float(z['trace'][-1,3]-z['trace'][b-a,3])
    clock=np.load(f/'j6-clock.npz')
    assert len(clock['at'])==len(ctrl) and np.array_equal(clock['observation'],clock['at']-1)
    n,l=np.unravel_index(raw.argmax(),raw.shape)
    v0=act[max(0,n-2),37+3*l:40+3*l]
    info=dict(source=str(f),signal=sha(f/'signals.npz'),raw_receipt=sha(f/'raw-result.json'),
      parent_receipt=d.PINS[i],completed=True,success=None,official_result='interrupted at postprocessing',full_replay=False,
      verified_physics=True,hard=hard,port=margin>=0,margin=margin,steps=len(raw),
      peak_N=float(raw[n,l]),peak_foot=['FL','FR','RL','RR'][l],peak_after_release_ms=float(n+1-off)*.2,
      peak_tick=int(n),peak_soft=bool(mask[n,l]),peak_p999_N=float(np.percentile(raw.max(1),99.9)),
      max_4ms_average_N=max(float(np.convolve(q,np.ones(20)/20,'valid').max()) for q in raw.T),
      impulse_near_peak_Ns=float(raw[max(0,n-10):n+10,l].sum()*.0002),above400_ms=float((raw.max(1)>400).sum()*.2),
      v_before_m_s=v0,work_J=float(np.sum(np.abs(act[:,1:13].astype(float)*act[:,13:25]))*.0002),
      directed_progress_m=None,slip_m=None,proxy_progress_3998ms_m=float(tr[-1,3]-tr[b-a,3]),
      prior_progress_3998ms_m=common_progress,
      edits=dict(verified=len(edits),first_tick=a+k0,max_abs_reconstruction_error=max(errors),
             velocity_fit_error=max(fiterr),max_delta=max(e[2]for e in edits),corrections=edits),
      actor=policy,fourth=events[3],lifts=len(events),confirmed=sum(e['confirmed_ms'] is not None for e in events),
      events=events,cache_hits=int((clock['forward_ns']==0).sum()),new_forwards=int((clock['forward_ns']>0).sum()))
    dff=paired['observed_differences']
    summary=dict(prefix_ticks=k0,cmd_after_onset_ms=dff['applied_ctrl']['first_ms'],grf_after_onset_ms=dff['raw_fz']['first_ms'],
        same_fourth=events[3]==prior['fourth'],fourth_confirmed=True,common_valid=False,peak_recovered=True,
        delta_peak_N=info['peak_N']-prior['peak_N'],peak_drop_pct=100*(1-info['peak_N']/prior['peak_N']),
        delta_max_4ms_average_N=info['max_4ms_average_N']-prior['max_4ms_average_N'],
        delta_work_J=info['work_J']-prior['work_J'])
    assert summary['cmd_after_onset_ms']==2*k0
    return dict(controls={'short_brake':prior},observed={'short_brake-normal':info},paired={'short_brake-normal':summary})
print(json.dumps({i:recover(i) for i in [5,49]},default=ca.native,allow_nan=False))
"""
if __name__=='__main__':
    cmd='cd /root/autodl-tmp/MCP-RL-p04-f29777866d3d;export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1;source scripts/autodl_d57_env.sh;export PYTHONPATH=$PWD/scripts:$PYTHONPATH;nice -n 16 python -B -'
    data=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=REMOTE.encode()))
    for i,v in data.items():print(i,v['paired'])
    (DEST/'recovered.json').write_bytes((json.dumps(data,indent=1,sort_keys=True)+'\n').encode())
