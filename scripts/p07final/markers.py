"""Read-only postprocessing of existing 500 Hz archives. No simulation or network evaluation."""
from pathlib import Path
import csv, json, subprocess as sp, sys

BASE=Path(__file__).resolve().parents[2]/'results/terrain_memory/p07'
REMOTE=r"""
import concurrent.futures as futures, hashlib, sys, os, json, numpy as np
from pathlib import Path
from p03.e11_work import model, sphere
import mujoco as mj
B=Path('/root/autodl-tmp')
MAIN='ed55f192dd8eeaf6d9caf0c5cb27817e32ec1a52'
MORE='7ee742344082023f290fb9b3426e87810dff66ee'
ARMS=['predict','events','band','coupled','holdonly','swaponly','holdband','swapband']

def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())

def first(y,edge):
    # Identical to P07 cause/sagittal first-signs: 400 ms moving mean,
    # reference at +800 ms, require six consecutive 20 ms endpoints.
    hit=np.isfinite(y)&(y-y[0]<=edge)
    a=np.flatnonzero(np.convolve(hit.astype(int),np.ones(6),mode='valid')>=6)
    return int((a[0]+45)*20) if len(a) else ''

def per_case(arg):
    seed,panel,arm=arg
    rev=MAIN if arm in ARMS[:4] else MORE
    job=f'P04-dev-S7-panel-{arm}-{seed}-{panel}'
    d=B/('MCP-RL-p04-'+rev[:12])/'work/p04'/job
    p=B/'MCP-RL-w61-joint/work/w61/pool/jobs'/(job+'.json')
    proof=read(B/'P04-release-20261212-d57/complete'/p.name)
    assert proof['ticket_sha256']==sha(p) and read(p)['exit_code']==0
    r=read(d/'receipt.json')
    assert r['ok'] and r['id']==job and r['source']==rev
    path=d/'recordings/native500.npz'
    assert sha(d/'score/cases.npz')==r['files']['score/cases.npz'] and sha(path)==r['files']['recordings/native500.npz']
    z=dict(np.load(d/'score/cases.npz'))
    with np.load(d/'score/work500.npz')as work:
        assert np.array_equal(z['world'],work['ids'])
        eligible=z['full']&z['before']&(work['progress_m'][:,0]>=.5*work['expected_m'][:,0])
    assert np.array_equal(z['world'],np.arange(64,384))
    m,ids,pin=model();sim=mj.MjData(m)
    assert abs(m.body_subtreemass[1]-15.206408)<1e-7
    J=np.empty((3,18));T=np.arange(200,1000)
    hold=z['restart'][:64,None]*10 + np.arange(-101,0)
    raw=z['restart'][-64:,None]*10 + T
    with np.load(path)as f:
        q=f['qpos']
        qh=q[hold,np.arange(64,128)[:,None]];qf=q[raw,np.arange(320,384)[:,None]]
        del q
        vh=f['qvel'][hold,np.arange(64,128)[:,None]]
        ff=f['fz'][raw,np.arange(320,384)[:,None]]
        tr=f['torque'][raw,np.arange(320,384)[:,None]]
    data=[]
    for j in range(64):
        for short in (True,False):
            i=j if short else j+256
            world=int(z['world'][i])
            assert world==(j+64 if short else j+320)
            duration=min(int(z['first'][i])+1,600)-int(z['restart'][i])
            y=dict(seed=seed,panel=panel,arm=arm,world=world,condition='stop' if short else 'compound',
                   elapsed_ms=duration*20,full=int(z['full'][i]),joint=int(z['exchange_joint'][i]),
                   late=int(z['fall_late'][i]),fall=int(z['fall'][i]),swap=int(z['post_switch_count'][i]>0),
                   pre_ok=int(eligible[i]),stop_fail=int(eligible[i] and not z['dense_settled'][i]))
            data.append(y)
            if short and eligible[i]:
                speed=np.linalg.norm(vh[j,:,:2],axis=1)
                assert bool(speed.max()>.05)==bool(y['stop_fail'])
                cm=[]
                for q,v in zip(qh[j],vh[j]):
                    sim.qpos[:]=q
                    mj.mj_kinematics(m,sim);mj.mj_comPos(m,sim)
                    mj.mj_jacSubtreeCom(m,sim,J,1)
                    cm.append(np.linalg.norm((J@v)[:2]))
                y.update(com_over=int(max(cm)>.05),com_peak=float(max(cm)),base_peak=float(max(speed)),
                         base_over50=int(max(speed[::10])>.05),last_bad_ms=int(200+2*np.flatnonzero(speed>.05)[-1]) if y['stop_fail'] else '')
            if short or duration<100:continue
            # Shapes 800 samples: t=0.402,...,2.000 s relative to release
            q=qf[j];f=ff[j].astype(float);mom=tr[j,:,[1,4]].astype(float).mean(0)
            C=[];P=[]
            for pos in q:
                sim.qpos[:]=pos
                mj.mj_kinematics(m,sim);mj.mj_comPos(m,sim)
                C.append(sim.subtree_com[1].copy());P.append(sim.xpos[m.geom_bodyid[ids[:2]]].copy())
            w,x,yq,zq=q[:,3:7].astype(float).T
            yaw=np.arctan2(2*(w*zq+x*yq),1-2*(yq*yq+zq*zq))
            rel=np.asarray(P)-np.asarray(C)[:,None,:]
            armx=rel[:,:,0]*np.cos(yaw[:,None])+rel[:,:,1]*np.sin(yaw[:,None])
            def sm(x):
                y=np.r_[0,x.reshape(-1,10).mean(1).cumsum()]
                return (y[20:]-y[:-20])/20
            front=sm(f[:,:2].sum(1));total=sm(f.sum(1))
            span=sm((f[:,:2]*armx).sum(1))/np.where(front>1.e-5,front,np.nan)
            torque=sm(mom)
            if np.isfinite(span[[0,-1]]).all() and min(total[0],total[-1])>1e-5:
                y.update(arm20=first(span,-.02),tau2=first(torque,-2),arm_change_mm=float(1000*(span[-1]-span[0])),
                         torque_change=float(torque[-1]-torque[0]),front_load_pp=float(100*(front[-1]/total[-1]-front[0]/total[0])))
    return data

if __name__=='__main__':
    tasks=[(s,p,a)for s in range(7911,7914)for p in ('now','lag30','straight')for a in ARMS]
    with futures.ProcessPoolExecutor(max_workers=3)as ex:
        rows=[r for g in ex.map(per_case,tasks)for r in g]
    print(json.dumps(rows,allow_nan=False,separators=(',',':')))
"""

def main():
    command="export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/root/autodl-tmp/MCP-RL-p04-ed55f192dd8e/scripts; exec ionice -c 3 nice -n 15 taskset -c 24,26,28 /root/autodl-tmp/MCP-RL-p04-ed55f192dd8e/work/envs/d57/bin/python -B -"
    data=json.loads(sp.check_output(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10','autodl-d57',command],input=REMOTE.encode()))
    assert len(data)==9216 and len(set((r['seed'],r['panel'],r['arm'],r['world'])for r in data))==9216
    def load(name):
        with (BASE/name).open(encoding='utf8')as f:return {t['id']:t for t in csv.DictReader(f)}
    a=load('cause/fall/first-signs.csv')
    b=load('cause/brake/cases.csv')
    for r in data:
        if r['arm']!='coupled':continue
        key=f"{r['seed']}-{r['panel']}-{r['world']}"
        if key in a and 'arm20'in r:
            for k in ('arm20','tau2'):
                assert (r[k]!='')==(a[key][k]!='' and int(a[key][k])<=2000),(key,k)
        if key in b:
            assert r['stop_fail']==1 and abs(float(b[key]['com_window_max'])-r['com_peak'])<1.e-6
    target=BASE/'final'
    target.mkdir(exist_ok=True,parents=True)
    with (target/'markers.csv').open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in data for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(data)
    print(len(data),'rows')
if __name__=='__main__':main()
