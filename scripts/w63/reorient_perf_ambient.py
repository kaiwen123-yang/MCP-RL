"""Matched MPC/allocation solves from a completed real native route's signed requests and full traces."""
import gzip
import hashlib
import json
import pickle
from pathlib import Path
import sys
from time import perf_counter
import mujoco
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial.transform import Rotation
import w62_common as common
from s1_w54_f_r52_backend import assemble_centroidal
from s1_w55_f_r55_backend import ENDPOINT_HOLDS,standing_stages
from w63.reorient_perf_solver import Ambient,CONTEXT,Module,reset

ROOT=Path(__file__).resolve().parents[2]
JOBS=ROOT/'work/w63/jobs'
SOURCE='d2-queue-nominal-a-e30'
JOB='perf-reorient-mpc-allocation-same-input'
def jobs(root):
    return [dict(id=JOB,slots=1,deps=[SOURCE],scratch_gib=.2,lane='perf',
                 argv=[sys.executable,'-u','-m','w63.reorient_perf_ambient'])]
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

class Controls:
    def __init__(self,raw):
        self.rows={}
        self.hashes={}
        for file in sorted((raw/'w55-f').glob('control-*.npz')):
            with np.load(file) as z:
                t,f,point=z['time'],z['force'],z['contact_force_point']
            self.hashes[file.name]=sha(file)
            for i,clock in enumerate(t):self.rows[round(clock/.002)]=(f[i],point[i])

def reconstruct(c,mission,raw,controls,trajectory,model,data,cfg):
    plan=c['last_plan'];t=plan['time'];k=round(t/.002)
    idx=int(np.argmin(abs(trajectory['time']-t)))
    if abs(trajectory['time'][idx]-t)>2.e-7:raise ValueError('MPC publication time is missing from the recorded trajectory')
    data.qpos[:]=trajectory['qpos'][idx];data.qvel[:]=trajectory['qvel'][idx];mujoco.mj_forward(model,data)
    base=c['base'];com=data.subtree_com[base].copy()
    inertia=np.zeros((3,3))
    for body in c['body_ids']:
        m=model.body_mass[body];r=data.xipos[body]-com;rot=data.ximat[body].reshape(3,3)
        inertia+=rot@np.diag(model.body_inertia[body])@rot.T+m*((r@r)*np.eye(3)-np.outer(r,r))
    jc=np.zeros((3,model.nv));jr=np.zeros_like(jc)
    mujoco.mj_jacSubtreeCom(model,data,jc,base);mujoco.mj_jacBody(model,data,None,jr,base)
    rpy=Rotation.from_matrix(data.xmat[base].reshape(3,3)).as_euler('xyz')
    omega=jr@data.qvel;x0=np.r_[rpy,com,omega,jc@data.qvel]
    feet=plan['feet'].copy();feet[:,:,2]-=c['radius'][None,:]
    feet[0]=controls.rows[k][1];contact=plan['contact'];ref=plan['reference'];n=len(contact);dt=cfg['mpc']['dt_s']
    if mission['phase'] in ENDPOINT_HOLDS:
        stages,_,_=standing_stages(c['mass'],inertia,x0,feet[:-1],contact,plan['times'],dt,cfg['force_pyramid_slope'])
    else:
        stages=[assemble_centroidal(c['mass'],inertia,ref[i,3:6],feet[i],rpy,omega,dt,cfg['force_pyramid_slope']) for i in range(n)]
    block_error=max(np.max(abs(stages[0][key]-plan['blocks'][key])) for key in ('A','B','c'))
    inputs=dict(x0=x0,reference=ref,last_force=controls.rows[k-1][0] if k else np.zeros((4,3)),contact=contact,
        force_normal_upper=plan['force_normal_upper'],stage_A=np.array([a['A'] for a in stages]),
        stage_B=np.array([a['B'] for a in stages]),stage_c=np.array([a['c'] for a in stages]))
    qp=common.assemble_force_horizon(inputs,cfg)
    if c['macro_request'][2] and np.any(c['w59_horizon_mask']):
        grad=qp['q'][12*(n+1):].reshape(n,4,3)
        offset=2*cfg['mpc']['force_regularization']*c['macro_request'][2]*c['mass']*9.81
        a,b=c['preference_pair'];mask=c['w59_horizon_mask']
        grad[mask,a,2]-=offset;grad[mask,b,2]+=offset
    return qp,contact,float(block_error)

def mpc_inputs(c,mission,raw,ctrl,track,m,d,cfg,directory,serial):
    begin=perf_counter();qp,chart,block_error=reconstruct(c,mission,raw,ctrl,track,m,d,cfg)
    assembly=perf_counter()-begin
    P=sparse.triu(qp['P'],format='csc');A=qp['A'].tocsc();q,l,u=qp['q'],qp['lower'],qp['upper']
    opts=dict(verbose=False,eps_abs=cfg['qp']['eps_abs'],eps_rel=cfg['qp']['eps_rel'],max_iter=cfg['qp']['max_iter'],
        polishing=True,adaptive_rho=True,adaptive_rho_interval=50,check_termination=25,warm_starting=True)
    tick=round(c['last_plan']['time']/.002);steps=len(chart);out={}
    for name in (('fresh','resident') if serial%2==0 else ('resident','fresh')):
        tic=perf_counter()
        solver=osqp.OSQP() if name=='fresh' else Ambient('mpc',(chart.shape,chart.tobytes()),enforce=False)
        solver.setup(P=P,q=q,A=A,l=l,u=u,**opts);s=solver.solve(raise_error=False);wall=perf_counter()-tic
        ax=A@s.x;z=ax.clip(l,u);v=float(np.max(abs(ax-z)))
        out[name]=dict(wall_s=wall,status=int(s.info.status_val),iterations=int(s.info.iter),violation=v,
            tolerance=float(opts['eps_abs']+opts['eps_rel']*max(np.max(abs(ax)),np.max(abs(z)))),
            operation=getattr(solver,'operation','setup'),x=s.x)
    x=out['fresh'].pop('x');y=out['resident'].pop('x')
    numeric=directory/f'mpc-{tick}.npz'
    if not numeric.exists():
        np.savez_compressed(numeric,Px=P.data,Pi=P.indices,Pp=P.indptr,Pshape=P.shape,Ax=A.data,Ai=A.indices,Ap=A.indptr,
            Ashape=A.shape,q=q,l=l,u=u,fresh_x=x,resident_x=y,chart=chart)
    reference=c['last_plan']['forces'];f=x[12*(steps+1):].reshape(steps,4,3)
    return dict(tick=tick,stage0_archive_delta=block_error,assembly_s=assembly,matched=out,
        fresh_vs_archived_force_inf_N=float(abs(f-reference).max()),matched_first_force_inf_N=float(abs(x-y)[12*(steps+1):12*(steps+2)].max()),
        full_solution_delta_inf=float(abs(x-y).max()),input_file=numeric.name)

def allocation(c,cfg,directory,serial):
    prev=c['w62_allocation'];active=np.asarray(c['w62_active'])
    preload=active & ~np.isin(np.arange(4),c['next_pair']) & ~c['load_bearing'] & c['moving']
    lo=preload*cfg['contact_events']['load_on_bodyweight_fraction']*c['mass']*9.81
    args=(c['last_plan']['forces'][0],prev['required'],prev['G'],prev['weights'],lo,prev['cap'],cfg['force_pyramid_slope'],
          c['mass']*9.81,c['w59_action_reference'],cfg['qp'])
    keys=(tuple(np.flatnonzero(prev['weights']>0).tolist()),tuple((lo>0).tolist()),float(cfg['force_pyramid_slope']),np.asarray(prev['weights'],dtype=float).tobytes(),float(c['mass']*9.81))
    CONTEXT['allocation']=keys
    saved=common.osqp
    result={}
    try:
        for name in (('fresh','resident') if serial%2==0 else ('resident','fresh')):
            common.osqp=osqp if name=='fresh' else Module('allocation')
            t=perf_counter();f,info=common.allocate(*args);wall=perf_counter()-t
            result[name]=dict(wall_s=wall,iterations=info['iterations'],status=info['allocation_status'],force=f)
    finally:common.osqp=saved
    fresh=result['fresh'].pop('force');resident=result['resident'].pop('force')
    tick=round(c['control_time']/.002)
    if result['fresh']['iterations']:
        np.savez_compressed(directory/f'allocation-{tick}.npz',desired=args[1],G=args[2],weights=args[3],
            lower_N=lo,upper_N=prev['cap'],mu=args[6],weight_N=args[7],preference_N=args[8],
            archive=prev['target'],fresh=fresh,resident=resident)
    return dict(tick=tick,constrained=bool(result['fresh']['iterations']),matched=result,
        fresh_vs_archived_force_inf_N=float(np.max(abs(fresh-prev['target']))),
        matched_force_inf_N=float(np.max(abs(fresh-resident))))

def main():
    src=read(JOBS/SOURCE/'source.json');raw=Path(src['raw']);out=JOBS/JOB;out.mkdir(exist_ok=True)
    case=read(Path(src['series'])/'episodes'/(src['attempt']+'-resolved.json'))['r12_configuration']['w54_f']
    model=mujoco.MjModel.from_binary_path(str(raw/'model.mjb'));data=mujoco.MjData(model)
    ctrl=Controls(raw)
    with np.load(raw/'trajectory.npz') as z:track={k:z[k] for k in ('time','qpos','qvel')}
    snapshot=raw/'w59-legal-requests';rows=[json.loads(s) for s in (snapshot/'manifest.jsonl').read_text().splitlines()]
    indices=np.unique(np.linspace(0,len(rows)-1,min(len(rows),64),dtype=int))
    mpc=[];alloc=[];sources=[]
    reset()
    for i in indices:
        row=rows[i];path=snapshot/row['file'];b=path.read_bytes()
        if hashlib.sha256(b).hexdigest()!=row['sha256']:raise ValueError('Snapshot hash mismatch')
        st=pickle.loads(gzip.decompress(b));c=st['controller']
        ma=mpc_inputs(c,st['mission'],raw,ctrl,track,model,data,case,out,int(i))
        try:aa=allocation(c,case,out,int(i))
        except common.ControllerNumericalFailure as e:
            aa=dict(tick=round(c['control_time']/.002),constrained=True,excluded_from_promotion=str(e))
        mpc.append(ma);alloc.append(aa)
        sources.append(dict(file=row['file'],sha256=row['sha256'],clock=st['time_s']))
    m_ok=all(r['stage0_archive_delta']<1e-7 and r['fresh_vs_archived_force_inf_N']<1e-3 and
             r['matched_first_force_inf_N']<=.01 and all(x['status'] in (1,2) and x['violation']<=x['tolerance']*(10 if x['status']==2 else 1)
             for x in r['matched'].values()) for r in mpc)
    hard=[r for r in alloc if r['constrained'] and 'matched' in r]
    a_ok=bool(hard) and all('matched' in r and r['fresh_vs_archived_force_inf_N']<1e-5 and r['matched_force_inf_N']<=.01 and
        all(x['status'] in (1,2) for x in r['matched'].values()) for r in alloc)
    def speed(rows):
        return sum(r['matched']['fresh']['wall_s'] for r in rows)/sum(r['matched']['resident']['wall_s'] for r in rows) if rows else None
    rec=dict(id=JOB,status='completed',source=SOURCE,src_result=src['episode_result'],source_trajectory_sha256=sha(raw/'trajectory.npz'),
        source_model_sha256=sha(raw/'model.mjb'),control_hashes=ctrl.hashes,snapshots=sources,denominator=len(indices),
        sampling='64 evenly spaced signed legal requests, or all when fewer; no replacement after failures',
        mpc_input_scope='Original full MPC assembler at the measured plan publication tick, original foot point and previous WBC force. Explicitly compare against the archived solution; mismatch excludes promotion.',
        mpc=mpc,allocation=alloc,mpc_measured_speed_ratio=speed(mpc),allocation_constrained_speed_ratio=speed(hard),
        constrained_allocation_states=len(hard),mpc_numeric_match=m_ok,allocation_numeric_match=a_ok,
        eligible=dict(mpc=m_ok and speed(mpc)>1.,allocation=bool(a_ok and speed(hard)>1.)),
        physics_steps=0,formal_used=0,deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    (out/'receipt.json').write_text(json.dumps(rec,allow_nan=False,indent=2)+'\n')

if __name__=='__main__':main()
