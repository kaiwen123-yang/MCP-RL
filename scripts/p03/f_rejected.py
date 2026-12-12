"""Read-only reconstruction of the F01 biasguard E300 rejected request.

Run python -B -m p03.f_rejected from a D57 checkout with scripts on PYTHONPATH.
No dynamics, optimization, command delivery or writes.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np


ROOT = Path("/root/autodl-tmp/MCP-RL-p03-f01-biasguard-56b10016f8de")
JOB = ROOT/"work/w63/jobs/P03-dev-F01-biasguard-E300"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(test, why):
    if not test:
        raise ValueError(why)


def main():
    receipt = json.loads((JOB/"receipt.json").read_bytes())
    require(receipt["stage_status"]=="technical_interruption" and receipt["physics_steps"]==257350
            and digest(receipt["native_result"])==receipt["native_sha256"]==
            "3a57d25c071c2cde35acbb6ab1deb460d8d14e8b6ed06ff04b7a4a18ef0605d6", "native result")
    contract=JOB/"execution-contract.json"
    require(digest(contract)==receipt["contract_sha256"]==
            "4ade59aa3b212683abff3f442745202dac1d764c2a5e008ded349077010fd206", "contract")
    sources=json.loads(contract.read_bytes())["w57_execution_sources"]
    from p02x.port import inward_torque
    require(digest(importlib.util.find_spec("p02x.port").origin)==sources["scripts/p02x/port.py"],
            "inward bound implementation drift")
    raw=Path(receipt["raw"])
    rec=raw/"w55-f"
    witness=rec/"rejected-bias-command.npz"
    control=rec/"control-00052.npz"
    require(digest(witness)=="2df445e38e8a49f2b5465a549e8f0178aa8dddcc15200c25a9b3643b45337055"
            and digest(control)=="635d8889eaca155871d7f40e0b8b16c2a95b132e6ad8f7cd4c805a4cd7155f01",
            "native witness drift")
    m=mujoco.MjModel.from_binary_path(str(raw/"model.mjb"))
    cfg=json.loads((rec/"manifest.json").read_bytes())["config"]
    with np.load(witness) as z:
        t=float(z["time_s"])
        issued, mapped, box, bias = (z[k] for k in ("issued","mapped","input_box","bias_estimate"))
    with np.load(control) as z:
        c={k:z[k][-1] for k in z.files}
    port=sorted(rec.glob("w63-port-*.npz"))[-1]
    with np.load(port) as z:
        last=float(z["time"][-1])
    h=c["inverse_dynamics_h"]
    v,q,a=c["v_joint"],c["q_joint"],c["qacc"][6:]
    f,on,mu=c["force"],c["active_wbc_contact"],cfg["force_pyramid_slope"]
    require(c["time"]==t and np.array_equal(box,m.actuator_ctrlrange)
            and np.array_equal(q+(c["tau_start"]+5*v)/60.,mapped)
            and np.array_equal(mapped-bias,issued), "clock, actuator or PD mismatch")
    excess=np.maximum(box[:,0]-issued,issued-box[:,1])
    idx,=np.flatnonzero(excess>0)
    i=int(idx)
    low,high=m.actuator_forcerange.T
    lo0,hi0=inward_torque(q,v,box,m.actuator_forcerange,bias)
    rows=[]
    def add(x,l,u):
        rows.append(np.stack([x,np.broadcast_to(l,x.shape),np.broadcast_to(u,x.shape)]))
    # Original 6 floating, 12 mean, 120 held, 16 friction, 12 force and
    # 24 reachability rows. The biasguard change affects only rows 18:30.
    add(c["dynamics_residual"]-h[:6],-h[:6],-h[:6])
    add(c["tau_mean"]-h[6:],low-h[6:],high-h[6:])
    for k in range(10):
        hk=h[6:]+60*(.0009-.0002*k)*v
        lb,ub=(lo0,hi0) if k==0 else (low,high)
        add(c["predicted_hold_torque"][k]-hk,lb-hk,ub-hk)
    cone=np.stack([f[:,0],-f[:,0],f[:,1],-f[:,1]],axis=1)-mu*f[:,2,None]
    add(cone.ravel(),-np.inf,0.)
    lower=np.where(on[:,None],-np.inf,np.zeros_like(f))
    upper=np.where(on[:,None],np.inf,np.zeros_like(f))
    lower[:,2]=np.where(on,c["preload_normal_lower"],0.)
    upper[:,2]=np.where(on,c["w62_caps_N"],0.)
    add(f.ravel(),lower.ravel(),upper.ravel())
    jl,ju=m.jnt_range[m.actuator_trnid[:,0]].T
    free=q+.002*v
    for coeff in (2.e-6,2.2e-6):
        add(a,(jl-free)/coeff,(ju-free)/coeff)
    y,l,u=np.hstack(rows)
    projected=np.clip(y,l,u)
    scale=max(abs(y).max(),abs(projected).max())
    tolerance=(cfg["qp"]["eps_abs"]+cfg["qp"]["eps_rel"]*scale)*(10 if c["solver_status"]==2 else 1)
    err=abs(y-projected)
    require(len(y)==190 and np.argmax(err)==18+i and issued[i]>box[i,1],"row identity")
    result=dict(job=receipt["job"],case_key=receipt["case_key"],native_sha256=receipt["native_sha256"],
        raw=str(raw),witness_sha256=digest(witness),control_sha256=digest(control),
        last_port_s=last,rejection_s=t,application_target_s=c["w63_application_time"],
        actuator_index_zero_based=i,actuator=m.actuator(i).name,joint=m.joint(m.actuator_trnid[i,0]).name,
        bias_rad=bias[i],mapped_rad=mapped[i],issued_rad=issued[i],upper_rad=box[i,1],
        excess_rad=excess[i],excess_ulps=excess[i]/abs(np.spacing(issued[i])),
        tau_start_Nm=c["tau_start"][i],original_upper_Nm=c["torque_upper"][i],inward_upper_Nm=hi0[i],
        inward_reserve_Nm=c["torque_upper"][i]-hi0[i],rows=len(y),worst_row_zero_based=int(np.argmax(err)),
        max_violation_Nm=err.max(),second_largest_abs_violation=np.sort(err)[-2],row_scale=scale,
        original_primal_tolerance=tolerance,maximum_tolerance_fraction=err.max()/tolerance,
        solver_status=int(c["solver_status"]),solver_iterations=int(c["solver_iterations"]),
        reduced_primal_residual=c["solver_primal_residual"],reduced_dual_residual=c["solver_dual_residual"],
        accepted_by_row_check=bool(c["solver_status"] in (1,2) and err.max()<=tolerance),
        exact_port_pass=bool((excess<=0).all()),new_physics_steps=0,new_qp_solves=0,
        scope="Last saved solution only. Exact feasibility of the complete QP remains undetermined.")
    print(json.dumps(result,allow_nan=False,default=lambda x:x.item()))


if __name__=="__main__":
    main()
