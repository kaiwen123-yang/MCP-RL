"""Evidentiary CPU / GPU replay for the numerical coupling. Soil identification is a separate gate."""
import sys,os,json,hashlib,time
from pathlib import Path
import numpy as np
from .resident import DATA,ROOT,OLD,put,read
from .ladder import sha
from .storage import check

def cpu(x,u,xml):
    import mujoco as mj
    m=mj.MjModel.from_xml_path(str(xml))
    d=mj.MjData(m)
    feet=[m.geom(s).id for s in ('FL','FR','RL','RR')]
    m.geom_contype[feet]=0;m.geom_conaffinity[feet]=0
    mj.mj_resetDataKeyframe(m,d,m.key('home').id)
    d.qpos[:]=x[:19];d.qvel[:]=x[19:]
    h=np.zeros(200*48);prev=np.zeros(4)
    jac=np.empty((3,m.nv));q=[];force=[]; floor=m.geom_pos[m.geom('floor').id,2]
    for ctrl in u:
        d.ctrl[:]=ctrl
        for _ in range(10):
            d.qfrc_applied[:]=0.
            mj.mj_forward(m,d)
            values=[]
            for j,g in enumerate(feet):
                point=d.geom_xpos[g]-[0.,0.,.022]
                ix,iy=np.floor((point[:2]+[.8,.48])/.02).astype(int)
                check(0<ix<198 and 0<iy<47,'left numerical bed')
                cell=int(ix*48+iy)
                z=max(0.,floor-point[2]-h[cell])
                mj.mj_jac(m,d,jac,None,point,m.geom_bodyid[g])
                v=jac@d.qvel
                fn=max(0.,20000*z-25*v[2]) if z>0 else 0.
                f=np.r_[-.45*fn*v[:2]/np.sqrt(v[:2]**2+.0001),fn]
                d.qfrc_applied[:]+=jac.T@f
                inc=max(0.,z-prev[j])*.08;prev[j]=z;h[cell]+=inc
                h[[cell-1,cell+1,cell-48,cell+48]]-=.05*inc
                values.append(fn)
            check(not any(c.geom1 in feet or c.geom2 in feet for c in d.contact),'duplicate support')
            mj.mj_step(m,d);force.append(values)
        q.append(d.qpos.copy())
    return np.array(q),np.array(force),h

def main(out):
    from .resident import read
    ref=ROOT.parent/'MCP-RL-p02x-a6abc1fd87f6/work/p02x'
    original=ref/'artifacts/L6_cpu/native.npz'
    xdoc=read(ref/'L6_cpu.json')
    check(xdoc['native_sha256']==sha(original),'native inputs')
    with np.load(original) as f:x,u=f['x'],f['u']
    mpath=ROOT.parent/'MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w59-b3-a-original-e30-a01/model/G1-project-go2.xml'
    check(sha(mpath)==xdoc['xml_sha256'],'XML')
    out.mkdir(parents=True,exist_ok=False)
    put(out/'issued.json',dict(command_sha256=xdoc['command_sha256'],xml_sha256=sha(mpath),adapter=sha(__file__),
        gpu=sha(Path(__file__).with_name('gpu.py')),denominator=1000,position_mm=10,angle_deg=1.,impulse=.05,event_p95_ms=10))
    # Run the native D57 ABI in a fresh process, before importing MJWarp 4.
    import subprocess
    subprocess.run([sys.executable,'-B','-m','p02x.coupled','native',str(out),str(original),str(mpath)],check=True)
    with np.load(out/'native.npz') as f:refq,reff,refh=f['q'],f['f'],f['h']
    from .gpu import make,score,wp,mw
    m,model,d,feet,h,prev,reaction,reset=make(2,x,4)
    mw.step(model,d);wp.synchronize()
    with wp.ScopedCapture() as cap:mw.step(model,d)
    reset();wp.synchronize()
    q=[];force=[]
    for row in u:
        wp.copy(d.ctrl,wp.array(np.tile(row,(2,1)),dtype=float))
        for _ in range(10):
            wp.capture_launch(cap.graph);force.append(-reaction.numpy()[0,:,2].copy())
        q.append(d.qpos.numpy()[0].copy())
    q=np.array(q);f=np.array(force);mem=h.numpy().copy()
    metrics=score(q,f,refq,reff)
    limits=m.jnt_range[m.actuator_trnid[:,0]]
    violation=int(np.sum(np.any((q[:,7:]<limits[:,0])|(q[:,7:]>limits[:,1]),axis=1)))
    other=d.qpos.numpy()[1].copy();mw.reset_data(model,d,wp.array(np.array([True,False]),dtype=bool))
    h[0:1].zero_();prev[0:1].zero_();reaction[0:1].zero_();wp.synchronize()
    iso=np.array_equal(d.qpos.numpy()[1],other) and np.array_equal(h.numpy()[1],mem[1]) and not h.numpy()[0].any()
    np.savez_compressed(out/'warp.npz',q=q,f=f,h=mem[0])
    result=dict(ok=True,passed=bool(metrics['matched'] and not violation and iso and np.count_nonzero(mem)>0),
       physical_s=2.,feedback_ticks=1000,cpu_physics_steps=10000,gpu_physics_steps=20000,
       joint_limit_ticks=violation,reset_isolated=bool(iso),command_sha256=xdoc['command_sha256'],
       surface_max_error_mm=float(abs(mem[0]-refh).max()*1000),native_sha256=sha(out/'native.npz'),
       gpu_sha256=sha(out/'warp.npz'),scope='identical numerical contact law; independent of soil calibration',**metrics)
    put(out/'receipt.json',result);print(json.dumps(result))
if __name__=='__main__':
    if sys.argv[1]=='native':
        with np.load(sys.argv[3]) as a:q,f,h=cpu(a['x'],a['u'],Path(sys.argv[4]))
        np.savez_compressed(Path(sys.argv[2])/'native.npz',q=q,f=f,h=h)
    else:main(Path(sys.argv[1]))

