"""Pure replay for the combined challenge. Run in its own scratch directory, CPU only."""
import os
import subprocess
from pathlib import Path
import ctypes as ct
import json
import hashlib
import concurrent.futures
import numpy as np
import mujoco as mj
from p03.e11_work import XML, model, sphere

B = Path('/root/autodl-tmp')
REV = 'ed55f192dd8eeaf6d9caf0c5cb27817e32ec1a52'
ROOT = B / ('MCP-RL-p04-' + REV[:12])
HERE = Path(__file__).resolve().parent
SCALE = np.tile([.18,.32,.4],4).astype('f4')
LEGS = ('FL','FR','RL','RR')
MASS = 15.206408
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def digest(*args):
    return hashlib.sha256(b''.join(x.tobytes() for x in args)).hexdigest()
def read(p):
    return json.loads(p.read_bytes())

def kinematics(q, v):
    lib = ct.CDLL(str(HERE / 'com.so'))
    fn = lib.project
    block = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    fn.argtypes = [ct.c_char_p,ct.c_int,block,block,block]
    fn.restype = ct.c_int
    out = np.empty((*q.shape[:-1],24),'f4')
    assert fn(os.fsencode(XML),q.size//19,q,v,out)==0
    return out

def check_kinematics(m,geom,q,v,k):
    rng=np.random.default_rng(105)
    pick=rng.integers(0,q.size//19,128)
    qc=q.reshape(-1,19)[pick].astype(float)
    vc=v.reshape(-1,18)[pick].astype(float)
    pos,_=sphere(qc,vc)
    d=mj.MjData(m)
    maxerr=np.zeros(4)
    for t,p in enumerate(pick):
        d.qpos[:]=qc[t];d.qvel[:]=vc[t];mj.mj_normalizeQuat(m,d.qpos)
        mj.mj_kinematics(m,d);mj.mj_comPos(m,d);mj.mj_comVel(m,d)
        y=k.reshape(-1,24)[p]
        mass=m.body_mass[:,None]
        center=(mass*d.xipos).sum(0)/mass.sum()
        jac=np.empty((3,m.nv));mj.mj_jacSubtreeCom(m,d,jac,1)
        expect_v=jac@vc[t]
        expected_L=np.zeros(3)
        for i in range(1,m.nbody):
            if m.body_mass[i] == 0: continue
            J=np.empty((3,m.nv));W=J.copy()
            mj.mj_jacBodyCom(m,d,J,W,i)
            R=d.ximat[i].reshape(3,3)
            expected_L+=R@(m.body_inertia[i]*(R.T@(W@vc[t])))+m.body_mass[i]*np.cross(d.xipos[i]-center,J@vc[t])
        maxerr=np.maximum(maxerr,[max(abs(center-y[:3])),max(abs(expect_v-y[3:6])),
                                  max(abs(expected_L-y[6:9])),max(abs(pos[t].ravel()-y[12:]))])
    assert max(maxerr)<1e-5,maxerr
    return maxerr.tolist()

def work(item):
    seed, panel=item[:2]
    arm=item[2] if len(item)==3 else 'coupled'
    tag=f'P04-dev-S7-panel-{arm}-{seed}-{panel}'
    prefix='' if arm=='coupled' else arm+'-'
    dest=HERE/f'{prefix}{seed}-{panel}.npz'
    assert not dest.exists(),dest
    d=ROOT/'work/p04'/tag
    ticket=B/'MCP-RL-w61-joint/work/w61/pool/jobs'/(tag+'.json')
    proof=read(B/'P04-release-20261212-d57/complete'/ticket.name)
    job=read(ticket); r=read(d/'receipt.json')
    assert job['state']=='ended' and job['exit_code']==0 and proof['ticket_sha256']==sha(ticket)
    assert r['source']==REV and r['id']==tag and r['ok'] and r['primary']=='exchange_joint'
    assert sha(d.parent/f'P04-dev-S7-gait-{arm}-{seed}'/'update-000512.pt')==r['checkpoint']
    for path in ['recordings/commands.npz','recordings/native500.npz','score/cases.npz']:
        assert sha(d/path)==r['files'][path]
    x=dict(np.load(d/'recordings/commands.npz'))
    z=dict(np.load(d/'score/cases.npz'))
    assert digest(*(x[k] for k in ('q0','v0','request','phases','omega','down_N','bias','cue')))==r['matrix']
    ids=np.arange(320,384); ix=np.searchsorted(z['world'],ids)
    assert np.array_equal(z['world'][ix],ids)
    with np.load(d/'recordings/native500.npz') as src:
        def array(k):
            return np.ascontiguousarray(src[k][:,320:].swapaxes(0,1))
        q,v,f,tau,ctrl,actor=[array(k) for k in ('qpos','qvel','fz','torque','ctrl','normalized_actor')]
    for key,y in [('pose',q),('vel',v),('ctrl',ctrl)]:
        assert np.array_equal(y[:,9::10],x[key][:,320:].swapaxes(0,1))
    m,geom,pin=model()
    assert np.all(m.geom_pos[geom]==0) and abs(m.body_subtreemass[1]-MASS)<1.e-6
    neutral=x['q0'][320:,7:]
    u=actor*SCALE+neutral[:,None,:]
    u[:,:,::3]+=x['bias'][:,320:].T[:,:,None].astype('f4')
    u=np.clip(u,*m.actuator_ctrlrange.astype('f4').T)
    err=float(np.max(abs(u[:,:,None]-ctrl.reshape(64,600,10,12))))
    assert err<1e-6,err
    kin=kinematics(q,v)
    check=check_kinematics(m,geom,q,v,kin)
    meta=[]
    for i,j in enumerate(ids):
        k=ix[i];a=int(x['stop'][j]);b=int(x['restart'][j]);end=min(int(x['first'][j])+1,600)
        kind='fall' if z['fall_late'][k] else 'pass' if z['exchange_joint'][k] else 'other'
        signature=digest(*(x[key][j]for key in ('q0','v0','phases','yaw0','vy0')),
                         *(x[key][:,j]for key in ('request','omega','down_N','bias','cue')))
        meta.append(dict(seed=seed,panel=panel,world=int(j),stop=a,go=b,end=end,kind=kind,signature=signature,
                         side='left' if j<352 else 'right',trace=r['files']['recordings/native500.npz'],matrix=r['matrix'],
                         actor_to_ctrl_max=err,kin_max=check,checkpoint=r['checkpoint'],xml=pin))
    np.savez(dest,meta=json.dumps(meta),q=q,v=v,f=f,tau=tau,ctrl=ctrl[:,9::10],actor=actor,kin=kin,
             cmd=x['request'][:,320:].T,omega=x['omega'][:,320:].T,q0=x['q0'][320:],v0=x['v0'][320:])
    return tag,check,err

if __name__=='__main__':
    assert mj.__version__=='3.2.3'
    mjdir=Path(mj.__file__).parent
    subprocess.run(['cc','-O3','-fPIC','-shared','-I'+str(mjdir/'include'),str(HERE/'com.c'),
                    '-Wl,-rpath,'+str(mjdir),str(mjdir/'libmujoco.so.3.2.3'),'-o',str(HERE/'com.so')],check=True)
    todo=[(seed,panel)for seed in range(7911,7917)for panel in ('now','lag30','straight') if not (HERE/f'{seed}-{panel}.npz').exists()]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(work,todo): print(result,flush=True)
