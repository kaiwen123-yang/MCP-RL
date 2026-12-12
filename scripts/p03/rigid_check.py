"""P03-dev-N01. First phase in each matched E05 group, fixed PD command replay.
Compare native CPU 50 vs 100 line-search iterations and the stored GPU path.
Does not infer which GPU world produced a warning or replace its result.
"""
import os,json,hashlib
from pathlib import Path
import numpy as np
import mujoco as mj
from p02x.resident import ROOT,OLD,FLAGS,PLAN,head,put,read
from p03.evidence import sha
from p03.odom import XML
D=ROOT.parent/'MCP-RL-p03-ef0d5af348f1/work/p03/P03-dev-E05-straight-7311'
OUT=ROOT/'work/p03/P03-dev-N01'
def compare(a,b):
    def metrics(v):
        return {'rms_mm':float(1000*np.sqrt(np.mean(np.sum(v[:,:3]**2,axis=1)))),
                'peak_mm':float(1000*np.linalg.norm(v[:,:3],axis=1).max()),
                'end_dy_mm':float(1000*v[-1,1]),'joint_peak_rad':float(abs(v[:,7:]).max())}
    return dict(first_2s=metrics((a-b)[:100]),common=metrics(a-b))
def main():
    assert os.environ['CODEX_HOOK']=='0' and os.environ['W61_SLOTS']
    assert sha(XML)==read(PLAN/'rigid.json')['xml_sha256']
    origin=read(D/'summary.json'); file=D/'evaluation.npz'
    assert sha(file)==origin['artifact_sha256'] and origin['checkpoint_update']==128
    ref=OLD/'work/w63/jobs/p01-v1-m630801-s63091-A/support/trajectory.npz'
    v=np.load(ref)['control'][0,20:38]
    m=mj.MjModel.from_xml_path(str(XML))
    assert m.opt.ls_iterations==50 and m.opt.timestep==.0002 and mj.__version__=='3.2.3'
    OUT.mkdir(exist_ok=False,parents=True)
    meta=dict(id=OUT.name,source=head(),input=sha(file),xml=sha(XML),native=mj.__version__,
              group_index=0,seed=7311,passed=False,scope='Open-loop numerical diagnostic, no qualification or force attribution.',**FLAGS)
    put(OUT/'issued.json',meta)
    rows={};pack={};steps=0
    with np.load(file) as z:
        q0,ctrl,pose,first=z['q0'],z['ctrl'],z['pose'],z['first']
        for j,g in enumerate(z['groups']):
            idx=64*j
            n=min(600,int(first[idx])+1)
            r=dict(decisions=n,stored_first=int(first[idx]),native={})
            refv=v.copy()
            if g.startswith('vy'):refv[1]+=float(g[2:])
            for it in (50,100):
                m.opt.ls_iterations=it
                d=mj.MjData(m);d.qpos[:]=q0[idx];d.qvel[:]=refv
                tr=[];first_bad=None
                lo,hi=m.jnt_range[m.actuator_trnid[:,0]].T
                for k in range(n):
                    d.ctrl[:]=ctrl[k,idx]
                    mj.mj_step(m,d,nstep=100)
                    assert np.all(np.isfinite(d.qpos)) and abs(d.time-(k+1)*.02)<1e-8
                    tr.append(d.qpos.copy());steps+=100
                    if first_bad is None and (d.qpos[2]<.12 or 1-2*(d.qpos[4]**2+d.qpos[5]**2)<.36 or
                                              np.any((d.qpos[7:]<lo)|(d.qpos[7:]>hi))):
                        first_bad=k
                key=f'g{j}_{it}'
                pack[key]=np.asarray(tr)
                r['native'][str(it)]=dict(first_bad=first_bad,warnings=[int(w.number) for w in d.warning],
                    end_lateral_m=float(tr[-1][1]-q0[idx,1]),vs_gpu=compare(pack[key],pose[:n,idx]))
            r['native_100_minus_50']=compare(pack[f'g{j}_100'],pack[f'g{j}_50'])
            rows[str(g)]=r
            put(OUT/'status.json',dict(meta,completed=len(rows),physics_steps=steps))
    np.savez_compressed(OUT/'native.npz',**pack)
    put(OUT/'summary.json',dict(meta,completed=len(rows),rows=rows,physics_steps=steps,
        artifact_sha256=sha(OUT/'native.npz'),state='done'))
if __name__=='__main__':main()
