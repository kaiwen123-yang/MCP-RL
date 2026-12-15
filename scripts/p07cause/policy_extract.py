"""Rebuild the 45 pre-decision inputs from immutable S7 logs. CPU, no simulation."""
import hashlib, json, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

SOURCE='ed55f192dd8eeaf6d9caf0c5cb27817e32ec1a52'
BASE=Path('/root/autodl-tmp')
ROOT=BASE/('MCP-RL-p04-'+SOURCE[:12])
OUT=BASE/'P07-policy-cpu-1215'
RUN=ROOT/'work/p04'
SEEDS=tuple(range(7911,7917))
PANELS=('now','lag30','straight')
K0=np.r_[64:128,320:384]
CFG=json.loads((ROOT/'experiments/terrain_memory/p02x/rigid.json').read_bytes())
SCALE=np.array(CFG['action_scale'],np.float32)
LOW=np.array([[-1.0472,-1.5708,-2.7227]]*2+[[-1.0472,-.5236,-2.7227]]*2,np.float32).ravel()
HIGH=np.array([[1.0472,3.4907,-.83776]]*2+[[1.0472,4.5379,-.83776]]*2,np.float32).ravel()

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def nowrite():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ.get('CODEX_HOOK')=='0'
    assert set(os.sched_getaffinity(0)) <= {32,33,34}
    assert Path.cwd()==OUT

def extract(x):
    nowrite()
    seed,panel=x
    tag=f'P04-dev-S7-panel-coupled-{seed}-{panel}'
    d=RUN/tag
    rec=json.loads((d/'receipt.json').read_bytes())
    assert rec['ok'] and rec['id']==tag and rec['source']==SOURCE and rec['seed']==seed and rec['panel']==panel and rec['arm']=='coupled'
    for f in ['recordings/commands.npz','recordings/native500.npz','score/cases.npz']:
        assert sha(d/f)==rec['files'][f]
    with np.load(d/'recordings/commands.npz') as z:
        a={k:z[k][:,K0] for k in ['request','omega','bias','down_N','cue','pose','vel','ctrl']}
        b={k:z[k][K0] for k in ['q0','v0','first','reason','stop','restart','phases']}
    with np.load(d/'score/cases.npz') as z:
        ix=np.searchsorted(z['world'],K0)
        assert np.array_equal(z['world'][ix],K0)
        for k in ('first','stop','restart','reason'):
            assert np.array_equal(z[k][ix],b[k])
        for k in ['exchange_joint','fall_late','full','dense_settled','before','pre_position_m','post_switch_count']:
            b[k]=z[k][ix]
    with np.load(d/'recordings/native500.npz') as z:
        gy=z['gyro_and_feedback'][:,K0]; act=z['normalized_actor'][:,K0]
    # Control t uses the initial state or last decision endpoint before the command.
    q=np.concatenate((b['q0'][None],a['pose'][:-1]),axis=0)
    v=np.concatenate((b['v0'][None],a['vel'][:-1]),axis=0)
    obs=np.zeros((600,len(K0),45),np.float32)
    live=np.arange(600)[:,None]<=b['first'][None]
    neutral=b['q0'][0,7:]
    assert np.array_equal(b['q0'][:,7:],np.broadcast_to(neutral,(len(K0),12)))
    obs[:,:,:12]=q[:,:,7:]-neutral
    obs[:,:,12:24]=v[:,:,6:]*np.float32(.1)
    expected=.5*(v[:,:,3:6]+np.concatenate((v[:1,:,3:6],v[:-1,:,3:6])))
    assert np.array_equal(expected[live],gy[:,:,:3][live])
    assert np.all(gy[0,:,3:]==0) and np.array_equal(gy[1:,:,3:][live[1:]],act[:-1][live[1:]])
    obs[:,:,24:27]=gy[:,:,:3]
    obs[1:,:,27]=np.cumsum((a['vel'][:-1,:,5]-a['omega'][:-1].astype(np.float32))*np.float32(.02),axis=0,dtype=np.float32)
    obs[:,:,28:40]=gy[:,:,3:]
    obs[:,:,40]=a['request'];obs[:,:,41]=a['omega'];obs[:,:,44]=a['cue']
    phase=b['phases'].astype(np.float32)
    for t in range(600):
        obs[t,:,42]=np.sin(phase);obs[t,:,43]=np.cos(phase)
        phase+=np.float32(.02*2*np.pi*2.4)
    biased=a['bias'].astype(np.float32)
    target=neutral+act*SCALE
    target[:,:,::3]+=biased[:,:,None]
    assert abs((np.clip(target,LOW,HIGH)-a['ctrl'])[live]).max()<3e-5
    assert np.isfinite(obs[live]).all()
    # Hash all command fields and initial conditions per world using the original data types.
    hashes=[]
    for i in range(len(K0)):
        h=hashlib.sha256()
        for k in ('q0','v0','phases','stop','restart'):h.update(b[k][i].tobytes())
        for k in ('request','omega','cue','down_N','bias'):h.update(a[k][:,i].tobytes())
        hashes.append(h.hexdigest())
    meta=dict(sha={f:rec['files'][f]for f in ('recordings/commands.npz','recordings/native500.npz','score/cases.npz')},
              checkpoint=rec['checkpoint'],matrix=rec['matrix'],seed=seed,panel=panel)
    np.savez(OUT/f'in-{seed}-{panel}.npz',obs=obs,act=act,ctrl=a['ctrl'],bias=biased,world=K0,hashes=hashes,
             meta=json.dumps(meta),**b)
    return seed,panel,int(live.sum()),int(b['fall_late'].sum()),int((b['full'] & ~b['dense_settled']).sum())

if __name__=='__main__':
    nowrite()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for r in pool.map(extract,[(s,p)for p in PANELS for s in SEEDS]):
            print(r,flush=True)
