"""Read only. Decompose stored E11 identity transitions, no simulator or GPU."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import hashlib, json, numpy as np
from pathlib import Path
import torch
torch.set_num_threads(1)
R = Path("/root/autodl-tmp")
def run(rev): return R/("MCP-RL-p03-"+rev)/"work/p03"
def read(p): return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
d = run('e1743a5548f0')/'P03-dev-E11-identity-7321-512'
s = read(d/'summary.json')
ck = run('339f26553b45')/s['training']/'update-000512.pt'
assert sha(ck)==s['actor_sha']==s['checkpoint']
assert sha(d/'commands.npz')==s['metrics']['artifact_sha256']
assert sha(d/'native500.npz')==s['native_sha']
with np.load(d/'commands.npz') as z: x=dict(z)
with np.load(d/'native500.npz') as z: raw=z['normalized_actor']
assert (x['first']==600).all()
n=np.flatnonzero(x['stop']>=0)
assert len(n)==320
cfg=read(run('339f26553b45').parents[1]/'experiments/terrain_memory/p02x/rigid.json')
scale=np.asarray(cfg['action_scale'],dtype=float)
state=torch.load(ck,map_location='cpu',weights_only=True)['actor']
w=[state[f'{i}.weight'].numpy().T.astype(float) for i in (0,2,4)]
c=[state[f'{i}.bias'].numpy().astype(float) for i in (0,2,4)]
q=x['pose'][:,:,7:]-x['q0'][None,:,7:]
v=x['vel']
err=np.cumsum(np.float32(.02)*(v[:,:,5]-x['omega'].astype(np.float32)),axis=0,dtype=np.float32)
ph=np.zeros((600,384),dtype=np.float32);ph[0]=x['phases']
for t in range(1,600): ph[t]=ph[t-1]+np.float32(.02*2*np.pi*2.4)
target=x['q0'][None,:,7:]+raw*scale
target[:,:,::3]+=x['bias'][:,:,None]
delta_u=np.max(abs(target-x['ctrl']))
groups=dict(joints=(0,12),joint_rates=(12,24),gyro=(24,27),gyro_error=(27,28),
            prior_output=(28,40),request=(40,42),phase=(42,44),pulse=(44,45))
def pct(a):return np.percentile(a,[5,50,95]).tolist()
def elu(a): return np.where(a>=0,a,np.expm1(a))
def divided(y,a,i):
    dy=np.diff(y,axis=1);da=np.diff(a,axis=1)
    deriv=1.-y[:,:-1]**2 if i==2 else np.minimum(1.,1.+y[:,:-1])
    return np.divide(dy,da,out=deriv,where=abs(da)>1.e-11)
def score(start,end):
    t=start[:,None]+np.arange(end)
    i=n[:,None]
    # Observations are BEFORE the current action. No reset occurs in this realization.
    obs=np.concatenate([q[t-1,i],v[t-1,i,6:]*.1,v[t-1,i,3:6],err[t-1,i,None],raw[t-1,i],x['request'][t,i,None],
                        x['omega'][t,i,None],np.sin(ph[t,i,None]),np.cos(ph[t,i,None]),x['cue'][t,i,None]],axis=-1).astype(float)
    y=obs
    coeff=[]
    for j in range(3):
        z=y@w[j]+c[j]
        y=elu(z) if j<2 else np.tanh(z)
        coeff.append(divided(y,z,j))
    err_max=float(abs(y-raw[t,i]).max())
    assert err_max<1e-5
    dy=np.diff(y,axis=1)
    g=dy*scale**2
    for j in reversed(range(3)):g=(g*coeff[j])@w[j].T
    dot=g*np.diff(obs,axis=1)
    tot=np.square(dy*scale).sum((1,2))
    parts={name:dot[:,:,lo:hi].sum((1,2))/tot for name,(lo,hi) in groups.items()}
    residual=float(abs(sum(parts.values())-1).max())
    assert residual<1.e-8
    # Interleaved polarity amplitude in the applied physical target
    yraw=x['ctrl'][t,i].astype(float)
    amp=(yraw*((-1.)**np.arange(end))[None,:,None]).mean(1)
    frac=np.square(amp).sum(1)/np.square(yraw-yraw.mean(1,keepdims=True)).sum(2).mean(1)
    return dict(worlds=len(n),pairs_per_world=end-1,actor_max_abs_error=err_max,denominator_min=float(tot.min()),
                reconstruction_residual=residual,frac25=pct(frac),amplitude25_rad=pct(np.sqrt(np.square(amp).mean(1))),
                target_delta_rms_rad=pct(np.sqrt(tot/((end-1)*12))),parts={k:pct(v) for k,v in parts.items()},
                parts_pooled={k:float((v*tot).sum()/tot.sum()) for k,v in parts.items()},
                channels_pooled=(dot.sum((0,1))/tot.sum()).tolist())
out=dict(directory=str(d),checkpoint=s['checkpoint'],commands=s['metrics']['artifact_sha256'],native=s['native_sha'],
         max_target_error_rad=float(delta_u),channels=groups,quantiles=[5,50,95],updates=0,physics_steps=0)
assert delta_u<1.e-5
for name,start,num in [('pre',x['stop'][n]-50,50),('stop_last_200ms',x['restart'][n]-10,10),
                       ('post',x['restart'][n],50),('late',x['restart'][n]+10,50)]:
    out[name]=score(start,num)
print(json.dumps(out,allow_nan=False))
