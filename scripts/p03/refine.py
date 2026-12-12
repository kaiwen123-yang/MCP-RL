"""P03-dev-F05. Offline WBC reconstruction at the rejected F01 biasguard request.

This script never integrates the state. It reassembles the objective and all
190 ordered hard rows, then tests an active-set correction on that static QP.
Prior command equality is conditional on a replacement triggered *only* on
exact port rejection. No score or qualification is transferred to a controller.
"""
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import mujoco
from p02x.port import inward_torque
from p03.f_rejected import JOB, ROOT as SOURCE, digest, require

OUT = Path(__file__).resolve().parents[2]/"work/p03/P03-dev-F05"
PIN = {
    "model.mjb":"098224a0a5a0ce9e0f225d618c7b3f4f9c53f050ac1999f7f9381c3a64968e35",
    "w55-f/manifest.json":"7383620e26d5ad6102654a4f1f6262993e74bf5623af0dcca5ff19154a31e522",
    "w55-f/control-00001.npz":"7bb99dd38e9d5dadb3765e68b85bf2980b2c41bbdc35065e0e5ce5f6e9ce6511",
    "w55-f/control-00052.npz":"635d8889eaca155871d7f40e0b8b16c2a95b132e6ad8f7cd4c805a4cd7155f01",
    "w55-f/drift-00052.npz":"9bcf64d2195ae7f34f65fb8bb1fcb522137078fa9e780f276cf18ef52b03e7ad",
    "w55-f/rejected-bias-command.npz":"2df445e38e8a49f2b5465a549e8f0178aa8dddcc15200c25a9b3643b45337055",
    "w55-f/w63-port-000025499.npz":"7f103a73203556b30ab36a99c427a2ffc1cf9e7785d3d75f388ca5b71df2164e",
}


def norm(x):
    return float(np.max(np.abs(x),initial=0.))


def state():
    receipt=json.loads((JOB/"receipt.json").read_bytes())
    p=JOB/"execution-contract.json"
    require(receipt["stage_status"]=="technical_interruption" and receipt["physics_steps"]==257350 and
            digest(receipt["native_result"])==receipt["native_sha256"]==
            "3a57d25c071c2cde35acbb6ab1deb460d8d14e8b6ed06ff04b7a4a18ef0605d6" and
            digest(p)==receipt["contract_sha256"]=="4ade59aa3b212683abff3f442745202dac1d764c2a5e008ded349077010fd206",
            "receipt drift")
    contract=json.loads(p.read_bytes())
    sources=contract["w57_execution_sources"]
    require(all(digest(SOURCE/k)==v for k,v in sources.items()) and
            digest(Path(__file__).resolve().parents[1]/"p02x/port.py")==sources["scripts/p02x/port.py"] and
            contract["w63"]["settings"]=={"queue":False,"transient":False} and
            contract["w63"]["perturbation"]["command_delay_ticks"]==1, "controller drift")
    raw=Path(receipt["raw"])
    require(all(digest(raw/k)==v for k,v in PIN.items()),"raw drift")
    rec=raw/"w55-f"
    def packet(name,index):
        with np.load(rec/name) as z:
            return {k:z[k][index] for k in z.files}
    c=packet("control-00052.npz",-1)
    drift=packet("drift-00052.npz",-1)
    with np.load(rec/"rejected-bias-command.npz") as z:
        rejected=dict(z)
    m=mujoco.MjModel.from_binary_path(str(raw/"model.mjb"))
    require(mujoco.__version__=="3.2.3" and c["time"]==drift["time"]==rejected["time_s"] and
            np.array_equal(c["w63_observed_q"],c["w63_predicted_q"]) and
            np.array_equal(c["w63_observed_v"],c["w63_predicted_v"]) and
            np.array_equal(m.actuator_ctrlrange,rejected["input_box"]), "state alignment")
    with np.load(rec/"control-00001.npz") as z:
        home=z["q_joint"][0]
    require(np.array_equal(home,m.key("home").qpos[7:]),"posture reference")
    return receipt,m,c,drift,rejected,home,json.loads((rec/"manifest.json").read_bytes())["config"]


def prior_ports(raw,z):
    # The issued commands are already the original controller outputs. Check
    # chronological completeness and the exact trigger over *every* prior row.
    chain=hashlib.sha256()
    n=bad=0
    margin=np.inf
    lo,hi=z["input_box"].T
    for p in sorted((raw/"w55-f").glob("w63-port-*.npz")):
        chain.update(bytes.fromhex(digest(p)))
        with np.load(p) as a:
            t=a["time"]
            u=a["issued"]
        require(norm(t-.002*np.arange(n,n+len(t)))<1.e-8 and np.isfinite(u).all(), "port chronology")
        n+=len(t)
        margin=min(margin,np.min(np.minimum(hi-u,u-lo)))
        bad+=int(np.any((u<lo)|(u>hi),axis=1).sum())
    require(n==25735 and abs(n*.002-float(z["time_s"]))<1.e-8 and bad==0 and
            np.array_equal(u[-1],z["committed"]), "prior port evidence")
    return dict(rows=n, rejected=bad, min_slack_rad=margin, sha256_chain=chain.hexdigest(),
                last_issued_s=t[-1], pending_before_rejection_rad=u[-1])


def assemble(m,c,drift,z,home,cfg):
    # Kinematics, composite inertia and velocity terms only. No mj_step or contact solve.
    d=mujoco.MjData(m)
    d.qpos[:]=c["w63_observed_q"]
    d.qvel[:]=c["w63_observed_v"]
    mujoco.mj_fwdPosition(m,d)
    mujoco.mj_fwdVelocity(m,d)
    M=np.empty((18,18))
    mujoco.mj_fullM(m,M,d.qM)
    h=d.qfrc_bias-d.qfrc_passive
    h[6:]+=c["friction_compensation"]
    q,v=c["q_joint"],c["v_joint"]
    req=np.r_[c["qacc"],c["force"].ravel()]
    require(np.array_equal(d.qpos[7:],q) and np.array_equal(d.qvel[6:],v) and
            np.array_equal(m.jnt_dofadr[m.actuator_trnid[:,0]],np.arange(6,18)), "joint order")
    base=m.body("trunk").id
    com=np.zeros((3,18)); rot=np.zeros_like(com)
    mujoco.mj_jacSubtreeCom(m,d,com,base)
    mujoco.mj_jacBody(m,d,None,rot,base)
    foot=np.zeros((4,3,18)); point=np.zeros_like(foot)
    for i,name in enumerate(("FL","FR","RL","RR")):
        g=m.geom(name).id
        mujoco.mj_jacGeom(m,d,foot[i],None,g)
        mujoco.mj_jac(m,d,point[i],None,c["contact_force_point"][i],int(m.geom_bodyid[g]))
    contact=c["foot_task_is_contact"]
    task_j=np.where(contact[:,None,None],c["J_rolling"],foot)
    bias_j=np.where(contact[:,None],drift["rolling_corrected"],drift["foot_corrected"])
    D=np.c_[M,-point.reshape(12,18).T]
    a=c["qacc"]
    checks=dict(h=norm(h-c["inverse_dynamics_h"]),Jforce=norm(point-c["J_contact_force"]),
        dynamics=norm(D@req+h-np.r_[c["dynamics_residual"],c["tau_mean"]]),
        com=norm(com@a+drift["COM_corrected"]-c["body_acceleration_achieved"]),
        angular=norm(rot@a+drift["base_angular"]-c["angular_acceleration_achieved"]),
        foot=norm(task_j@a+bias_j-c["feet_acceleration_achieved"]),drift=norm(bias_j-c["feet_Jdotv"]))
    w=cfg["wbc"]
    P=np.eye(30)*2.e-5
    g=np.zeros(30)
    def task(J,b,weight):
        B=np.zeros((len(J),30)); B[:,:J.shape[1]]=J
        P[:]+=2*weight*(B.T@B)
        g[:]-=2*weight*(B.T@b)
    task(com,c["body_acceleration_reference"]-drift["COM_corrected"],w["body_weight"])
    task(rot,c["angular_acceleration_reference"]-drift["base_angular"],w["orientation_weight"])
    for i,mode in enumerate(c["mode"]):
        weight=0. if mode==5 else w["swing_weight" if mode==0 else "stance_weight"]
        task(task_j[i],c["feet_acceleration_reference"][i]-bias_j[i],weight)
    Ap=np.eye(30)[6:18]; force=np.eye(30)[18:]
    task(Ap,w["posture_kp"]*(home-q)-w["posture_kd"]*v,w["posture_weight"])
    task(force,c["redistributed_force_target"].ravel(),w["force_weight"])
    # Replicate the original 190-row order. Tighten only Tstart exactly as in
    # the archived biasguard, including the order of FP64 additions.
    low,high=m.actuator_forcerange.T
    box=m.actuator_ctrlrange
    lower,upper=inward_torque(q,v,box,m.actuator_forcerange,z["bias_estimate"])
    start_lo=np.maximum(low,60*(box[:,0]-q)-5*v)
    start_hi=np.minimum(high,60*(box[:,1]-q)-5*v)
    dt=m.opt.timestep
    times=np.arange(10)*dt
    vc=60.*times
    ac=5.*times+30.*times*(times+dt)
    T=D[6:]+ac.mean()*Ap
    h0=h[6:]+vc.mean()*v
    rows=[]
    def add(mat,l,u):
        rows.append((mat,np.broadcast_to(l,len(mat)),np.broadcast_to(u,len(mat))))
    add(D[:6],-h[:6],-h[:6])
    add(D[6:],low-h[6:],high-h[6:])
    add(T,start_lo-h0+np.maximum(lower-start_lo,0.),start_hi-h0+np.minimum(upper-start_hi,0.))
    for vel,acc in zip(vc[1:],ac[1:]):
        hk=h0-vel*v
        add(T-acc*Ap,low-hk,high-hk)
    mu=cfg["force_pyramid_slope"]
    cone=np.kron(np.eye(4),np.array([[1,0,-mu],[-1,0,-mu],[0,1,-mu],[0,-1,-mu]]))
    add(cone@force,-np.inf,0.)
    on=c["active_wbc_contact"]
    fl=np.where(on[:,None],-np.inf,np.zeros((4,3)))
    fu=np.where(on[:,None],np.inf,np.zeros((4,3)))
    fl[:,2]=np.where(on,c["preload_normal_lower"],0.)
    fu[:,2]=np.where(on,c["w62_caps_N"],0.)
    add(force,fl.ravel(),fu.ravel())
    jl,ju=m.jnt_range[m.actuator_trnid[:,0]].T
    free=q+.002*v
    for coeff in (2.e-6,.5*.002*(.002+dt)):
        add(Ap,(jl-free)/coeff,(ju-free)/coeff)
    A,l,u=[np.concatenate(x) for x in zip(*rows)]
    require(A.shape==(190,30) and np.all(l<=u),"row assembly")
    oldtau=T@req+h0
    checks.update(hold=norm(oldtau[None,:]-vc[:,None]*v-ac[:,None]*a[6:]-c["predicted_hold_torque"]),
                  mapped=norm(q+(oldtau+5*v)/60-z["mapped"]), torque=norm(oldtau-c["tau_start"]))
    require(max(checks.values())<1.e-9, "inconsistent dynamics or references "+repr(checks))
    return dict(P=P,g=g,A=A,l=l,u=u,T=T,h0=h0,original=req),checks


def errors(A,l,u,x):
    y=A@x
    return np.maximum(l-y,y-u)


def refine(P,g,A,l,u,original,**unused):
    """Small deterministic active-set KKT solve. No independent command clipping.

    Eliminate the structurally fixed zero reaction coordinates exactly. Normalize
    remaining constraint rows, solve for primal/dual jointly, and check original
    units independently. Nonconvergence is never an infeasibility certificate.
    """
    keep=np.ones(30,bool)
    inactive=np.flatnonzero((l[154:166]==0)&(u[154:166]==0))
    keep[18+inactive]=False
    equal=np.flatnonzero(l==u)
    eq=equal[equal<6]
    require(len(eq)==6 and len(equal)==6+len(inactive),"unhandled equality")
    B=A[:,keep]
    movable=np.linalg.norm(B,axis=1)>0.
    require(np.all(l[~movable]<=0.) and np.all(u[~movable]>=0.),"constant row")
    right=np.flatnonzero(movable & (l!=u) & np.isfinite(u))
    left=np.flatnonzero(movable & (l!=u) & np.isfinite(l))
    keys=np.r_[right,left]
    signs=np.r_[np.ones(len(right)),-np.ones(len(left))]
    C=B[keys]*signs[:,None]
    b=np.r_[u[right],-l[left]]
    lengths=np.linalg.norm(C,axis=1)
    H=P[np.ix_(keep,keep)]
    q=g[keep]
    x0=original[keep]
    active=list(np.flatnonzero(C@x0>b))
    # Only for the internal active-set solve. Original row bounds remain
    # immutable and are used for certification, including the exact PD port.
    guard=128*np.finfo(float).eps*(1.+abs(b)+abs(C)@abs(x0))
    history=[]
    for iteration in range(24):
        R=np.vstack((B[eq],C[active]))
        rhs=np.r_[l[eq],(b-guard)[active]]
        scale=np.linalg.norm(R,axis=1)
        K=R/scale[:,None]
        system=np.block([[H,K.T],[K,np.zeros((len(K),len(K)))]])
        target=np.r_[-q,rhs/scale]
        solution=np.linalg.solve(system,target)
        for _ in range(2):
            residual=target.astype(np.longdouble)-system.astype(np.longdouble)@solution.astype(np.longdouble)
            solution+=np.linalg.solve(system,residual.astype(float))
        x=np.zeros(30);x[keep]=solution[:len(q)]
        multipliers=solution[len(q):]/scale
        dual=multipliers[len(eq):]
        gap=C@x[keep]-b
        history.append(dict(active=keys[active],sides=signs[active],multiplier=dual,
                            worst_inequality=float(gap.max()),condition=float(np.linalg.cond(system))))
        if np.min(dual,initial=0.) < -1.e-9:
            active.pop(int(np.argmin(dual)))
            continue
        violation=gap/lengths
        if np.max(violation)>0:
            add=int(np.argmax(violation))
            if add in active:
                break
            active.append(add)
            continue
        lam=np.zeros(190)
        lam[eq]=multipliers[:6]
        lam[keys[active]]=dual*signs[active]
        grad=P@x+g+A.T@lam
        lam[154+inactive]=-grad[18+inactive]
        stationarity=norm(P@x+g+A.T@lam)
        return x,lam,dict(iterations=iteration+1,history=history,
                          stationarity_inf=stationarity,guard_active=guard[active],
                          complementarity_inf=norm(dual*gap[active]),min_multiplier=float(dual.min()) if len(dual) else 0.)
    raise ArithmeticError("active-set iteration unresolved, no infeasibility certificate")


def inspect(x,m,c,z,problem):
    A,l,u=problem["A"],problem["l"],problem["u"]
    tau=problem["T"]@x+problem["h0"]
    mapped=c["q_joint"]+(tau+5*c["v_joint"])/60.
    issued=mapped-z["bias_estimate"]
    lo,hi=m.actuator_ctrlrange.T
    slack=np.minimum(mapped-lo,hi-mapped)
    issued_slack=np.minimum(issued-lo,hi-issued)
    err=errors(A,l,u,x)
    eq=l==u
    # Local roundoff budget per equality only. Non-equalities and commands
    # must satisfy their original numerical bounds with no tolerance added.
    tol=128*np.finfo(float).eps*(1.+abs(A[eq])@abs(x)+abs(l[eq]))
    return dict(objective=float(.5*x@problem["P"]@x+problem["g"]@x),
        abs_eq_inf=norm(err[eq]),max_eq_budget_fraction=float(np.max(err[eq]/tol)),
        non_eq_excess=float(max(0.,np.max(err[~eq]))),violated_inequalities=np.flatnonzero((~eq)&(err>0)),
        inequality_excesses=err[(~eq)&(err>0)],
        worst_inequality_row=int(np.argmax(np.where(eq,-np.inf,err))) if np.max(err[~eq])>0 else None,
        constraint_pass=bool(np.all(err[eq]<=tol) and np.all(err[~eq]<=0.)),
        mapped_slack_min_rad=slack.min(),issued_slack_min_rad=issued_slack.min(),
        port_pass=bool(np.all(slack>=0) and np.all(issued_slack>=0)),mapped_rad=mapped,issued_rad=issued,
        tau_start_Nm=tau,changed_issued_inf_rad=norm(issued-z["issued"]))


def run():
    receipt,m,c,d,z,home,cfg=state()
    prior=prior_ports(Path(receipt["raw"]),z)
    problem,checks=assemble(m,c,d,z,home,cfg)
    old=inspect(problem["original"],m,c,z,problem)
    # Keep the tiny nonzero inactive-foot cone residual in the output. It is
    # not the actuator excess that caused rejection at index 20.
    require(not old["port_pass"] and old["worst_inequality_row"]==20 and
            abs(old["non_eq_excess"]-5.709242569373885e-6)<1.e-11, "rejection not reproduced")
    x,lam,kkt=refine(**problem)
    new=inspect(x,m,c,z,problem)
    delta=new["issued_rad"]-z["issued"]
    ok=bool(new["constraint_pass"] and new["port_pass"] and kkt["stationarity_inf"]<1.e-8 and
            kkt["complementarity_inf"]<1.e-8 and kkt["min_multiplier"]>=-1.e-9)
    return dict(id="P03-dev-F05",source=receipt["job"],source_hashes=PIN,source_raw=receipt["raw"],
        original_case=receipt["case_key"],original_status=receipt["stage_status"],prior_ports=prior,
        old=old,refined=new,kkt=kkt,reconstruction_errors=checks,rows=190,variables=30,
        numerical_certificate=ok,first_changed_issue_s=float(c["time"]) if ok else None,
        earliest_possible_application_s=float(c["w63_application_time"]) if ok else None,
        issued_delta_rad=delta,largest_delta_actuator=m.actuator(int(np.argmax(abs(delta)))).name,
        qacc_change_inf=norm(x[:18]-problem["original"][:18]),
        force_change_inf_N=norm(x[18:]-problem["original"][18:]),
        new_physics_steps=0,continued_old_episode=False,qualification_usable=False,
        scope="One static WBC reconstruction from FP64 state, reference, drift and Jacobian records. "
              "No archived objective matrix or warm-start duals. Candidate replaces only a rejected request. "
              "The earlier queued command is unchanged. Future command consumption and route behavior untested."),dict(
                  **problem,refined=x,multipliers=lam,old_errors=errors(problem["A"],problem["l"],problem["u"],problem["original"]),
                  new_errors=errors(problem["A"],problem["l"],problem["u"],x))


if __name__=="__main__":
    require(os.environ.get("W61_SLOTS") and os.environ.get("CODEX_HOOK")=="0","original W61 lease required")
    OUT.mkdir(parents=True,exist_ok=False)
    report,arrays=run()
    matrix=OUT/"static-qp.npz"
    np.savez_compressed(matrix,**arrays)
    report["matrix_sha256"]=digest(matrix)
    data=json.dumps(report,indent=2,allow_nan=False,default=lambda x:x.tolist())
    tmp=OUT/"summary.tmp"
    tmp.write_text(data+"\n")
    tmp.replace(OUT/"summary.json")
    print(data)
