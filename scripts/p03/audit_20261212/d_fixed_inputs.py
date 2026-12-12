"""CPU-only algebraic probes of a fixed map. No simulator, clocks, rewards or updates."""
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
d=run('e1743a5548f0')/'P03-dev-E11-identity-7321-512'
s=read(d/'summary.json')
ck=run('339f26553b45')/s['training']/'update-000512.pt'
assert sha(ck)==s['actor_sha']==s['checkpoint']
assert sha(d/'commands.npz')==s['metrics']['artifact_sha256']
assert sha(d/'native500.npz')==s['native_sha']
with np.load(d/'commands.npz') as z:x=dict(z)
with np.load(d/'native500.npz') as z:raw=z['normalized_actor']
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
for t in range(1,600):ph[t]=ph[t-1]+np.float32(.02*2*np.pi*2.4)
def pct(a):return np.percentile(a,[5,50,95]).tolist()
def elu(a):return np.where(a>=0,a,np.expm1(a))
def rms(dy):return np.sqrt(np.square(dy*scale).mean(-1))
def observations(t,i):
    return np.concatenate([q[t-1,i],v[t-1,i,6:]*.1,v[t-1,i,3:6],err[t-1,i,None],raw[t-1,i],x['request'][t,i,None],
                           x['omega'][t,i,None],np.sin(ph[t,i,None]),np.cos(ph[t,i,None]),x['cue'][t,i,None]],axis=-1).astype(float)
def actor(y):return np.tanh(elu(elu(y@w[0]+c[0])@w[1]+c[1])@w[2]+c[2])
def probe(start):
    t=start[:,None]+np.arange(2)
    i=n[:,None]
    # Two observed states per world. Keep all components except a_prev fixed.
    x0=observations(t,i)
    logged=raw[t,i].astype(float)
    delta=rms(logged-x0[:,:,28:40])
    trace={}
    for initialization in ('observed','neutral'):
        h=x0.copy()
        if initialization=='neutral':h[:,:,28:40]=0
        a1=h[:,:,28:40].copy()
        a2=None
        history={}
        for j in range(1,129):
            u=actor(h)
            if j==1 and initialization=='observed':
                error=float(abs(u-logged).max());assert error<1.e-5
            if j in (2,4,8,16,32,64,128):
                change=rms(u-a1)
                back2=rms(u-a2)
                history[str(j)]=dict(step_rms_rad=pct(change),lag2_rms_rad=pct(back2),
                        fraction_of_real_step=pct(change/delta),
                        residual_lt_1e_minus5=int((change<1.e-5).sum()),
                        large_period2=int(((change>.05)&(back2<1.e-5)).sum()))
            a2,a1=a1,u
            h[:,:,28:40]=u
        trace[initialization]=history
        if initialization=='observed':last=u.copy()
        else:tie=pct(rms(last-u))
    # Second input differs from first by one true sample. Swap one input group
    # from the first into the second. This is feedforward sensitivity only.
    ratios={}
    base=actor(x0[:,0]);alt=actor(x0[:,1]);contrast=rms(alt-base)
    for name,indices in dict(last=list(range(28,40)),gyro=[24,25,26],gyro_x=[24],
                              last_gyro=[24,25,26]+list(range(28,40)),
                              last_gyro_rates=list(range(12,27))+list(range(28,40)),
                              phase=[42,43]).items():
        test=x0[:,1].copy()
        test[:,indices]=x0[:,0,indices]
        diff=rms(actor(test)-base)
        ratios[name]=dict(step_rms_rad=pct(diff),fraction_remaining=pct(diff/contrast))
    return dict(worlds=len(i),observed_pairs=320,fixed_states=640,forward_error=error,
                true_adjacent_target_rms_rad=pct(contrast),coordinate_holds=ratios,
                fixed_observation_iterations=trace,initialization_end_difference_rad=tie)
out=dict(source=str(d),checkpoint=s['checkpoint'],commands=s['metrics']['artifact_sha256'],native=s['native_sha'],quantiles=[5,50,95],
         physics_steps=0,updates=0,closed_loop_rollouts=0)
for j in (10,25,46):out[f'release_plus_{j}_ticks']=probe(x['restart'][n]+j)
print(json.dumps(out,allow_nan=False))
