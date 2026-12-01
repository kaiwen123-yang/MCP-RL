"""Reassemble the logged Go2 WBC in original units and factor its fixed-chart feasible set."""
import numpy as np
from scipy.linalg import block_diag,solve_triangular
from scipy import sparse
import osqp
from common import CFG

D=30
R=196
W=24
SEL=np.eye(D)[6:18]
FORCE=np.eye(D)[18:]
SLOPE=.5/np.sqrt(2)
def padded(x,n,m=0):
    ret=np.zeros((n,m) if m else n)
    if m:ret[:len(x),:x.shape[1]]=x
    else:ret[:len(x)]=x
    return ret


def assemble(s,release):
    M=s['M'];J=s['J_contact_force'].reshape(12,18)
    dyn=np.column_stack((M,-J.T));act=dyn[6:];inverse=s['inverse_dynamics_h']
    v=s['v_joint'];qj=s['q_joint'];modes=s['mode'].astype(int)
    native=s['active_wbc_contact'].astype(bool)
    on=native.copy();pair=s['component'].astype(int)
    if release:on[pair]=False
    joints=s['actuator_range']
    times=np.arange(10)*.0002;vc=60*times;ac=5*times+30*times*(times+.0002)
    T=act+ac.mean()*SEL
    start_bias=inverse[6:]+vc.mean()*v
    rows=[dyn[:6],act,T];lo=[-inverse[:6],joints[:,0]-inverse[6:],s['torque_lower']-start_bias]
    hi=[lo[0],joints[:,1]-inverse[6:],s['torque_upper']-start_bias]
    for a,b in zip(vc[1:],ac[1:]):
        rows.append(T-b*SEL)
        lo.append(joints[:,0]-start_bias+a*v);hi.append(joints[:,1]-start_bias+a*v)
    cone=np.array([[1.,0,-SLOPE],[-1.,0,-SLOPE],[0,1.,-SLOPE],[0,-1.,-SLOPE]])
    rows.extend([block_diag(*([cone]*4))@FORCE,FORCE,SEL,SEL])
    low=np.full((4,3),-np.inf);high=-low.copy()
    low[:,2]=s['preload_normal_lower'];high[:,2]=s['w62_caps_N'];low[~on]=0;high[~on]=0
    qfree=qj+.002*v;lim=s['joint_range']
    lo.extend([np.full(16,-np.inf),low.ravel(),(lim[:,0]-qfree)/.000002,(lim[:,0]-qfree)/.0000022])
    hi.extend([np.zeros(16),high.ravel(),(lim[:,1]-qfree)/.000002,(lim[:,1]-qfree)/.0000022])
    A=np.vstack(rows);lo=np.concatenate(lo);hi=np.concatenate(hi)
    P=2e-5*np.eye(D);linear=np.zeros(D)
    def add(J,tgt,weight):
        nonlocal P,linear
        P+=2.*weight*J.T@J
        linear-=2.*weight*(J.T@tgt)
    for k,res in [('Jcom','body_acceleration_residual'),('Jr','angular_acceleration_residual')]:
        j=np.pad(s[k],((0,0),(0,12)))
        add(j,s[k]@s['qacc']-s[res],10.)
    jm=np.where(np.isin(modes,[1,3,4])[:,None,None],s['J_rolling'],s['Jcenter']).copy()
    weight=np.where(modes==5,0.,np.where(modes==0,50.,100.))
    if release:
        jm[pair]=s['Jcenter'][pair];weight[pair]=50.
    footmap=np.zeros((D,12))
    for leg in range(4):
        j=np.pad(jm[leg],((0,0),(0,12)))
        add(j,s['feet_acceleration_reference'][leg]-s['feet_Jdotv'][leg],weight[leg])
        footmap[:,3*leg:3*leg+3]=2*weight[leg]*j.T
    add(SEL,20*(s['home']-qj)-5*v,.02)
    target=s['redistributed_force_target'].copy()
    # Fixed causal wrench reallocation for the requested diagonal, at the observed contacts.
    # The common force/torque constraints are retained in the complete program below.
    if release:
        from w62_common import allocate
        upper=np.where(on,s['w62_caps_N'],0.)
        if np.any(on):
            target,_=allocate(s['mpc_force'],s['required_wrench'],s['w62_allocation_G'],on.astype(float),
                             np.where(on,s['preload_normal_lower'],0.),upper,SLOPE,15.206408*9.81,
                             np.zeros((4,3)),dict(eps_abs=1e-6,eps_rel=1e-6,max_iter=4000))
        else:target[:]=0.
    add(FORCE,target.ravel(),.01)
    return dict(P=P,q=linear,A=A,lo=lo,hi=hi,footmap=footmap,force_map=.02*FORCE.T,
                command_T=T,command_bias=start_bias,target=target,native_z=np.r_[s['qacc'],s['force'].ravel()])


def factor(m):
    A=m['A'];lo=m['lo'];hi=m['hi'];P=m['P'];q=m['q'];eq=lo==hi
    U,sv,V=np.linalg.svd(A[eq],full_matrices=True);rk=sum(sv>max(A[eq].shape)*np.finfo(float).eps*sv[0])
    z0=V[:rk].T@((U[:,:rk].T@lo[eq])/sv[:rk]);N=V[rk:].T
    L=np.linalg.cholesky(N.T@P@N)
    T=solve_triangular(L,N.T,lower=True).T
    non=~eq;B=A[non]@T
    norm=np.linalg.norm(B,axis=1);moving=norm>1.e-12
    l=lo[non]-A[non]@z0;h=hi[non]-A[non]@z0
    const=max(float(np.max(l[~moving],initial=0)),float(np.max(-h[~moving],initial=0)),
              float(np.max(abs(A[eq]@z0-lo[eq]),initial=0)))
    B=B[moving]/norm[moving,None]
    l=l[moving]/norm[moving];h=h[moving]/norm[moving]
    n=len(B);d=T.shape[1];rho=CFG['rho']
    # Neutral padded inequality rows only occupy the trailing shape in a mixed-rank batch.
    Bp=padded(B,R,W);low=np.full(R,-np.inf);high=np.full(R,np.inf);low[:n]=l;high[:n]=h
    count=np.linalg.inv(np.eye(W)+rho*Bp.T@Bp)
    return dict(T=padded(T,D,W),z0=z0,B=Bp,low=low,high=high,scales=padded(norm[moving],R),Minv=count,
       bias=padded(-T.T@(P@z0+q),W),gain=padded(T.T@m['footmap'],W,12),
       force_gain=padded(T.T@m['force_map'],W,12),cmd=m['command_T'],cmd_bias=m['command_bias'],
       Fref=m['target'],constant_violation=const,rank=rk)


def native_osqp(m):
    q=osqp.OSQP()
    q.setup(P=sparse.csc_matrix(np.triu(m['P'])),q=m['q'],A=sparse.csc_matrix(m['A']),l=m['lo'],u=m['hi'],
        verbose=False,eps_abs=1e-6,eps_rel=1e-6,max_iter=4000,polishing=True,adaptive_rho_interval=50)
    r=q.solve(raise_error=False)
    return int(r.info.status_val),r.x


def rates(s,phase):
    # C2 foot trajectory variation with a common horizontal landing shift and apex perturbation.
    from s1_w54_f_r52_backend import quintic,curve
    z=np.zeros(3)
    def one(land,apex):
        mid=.5*land+apex;vmid=land/.2
        part=quintic(z,z,z,mid,vmid,z,.1) if phase<=.1 else quintic(mid,vmid,z,land,z,z,.1)
        pp,vv,aa=curve(part,phase if phase<=.1 else phase-.1)
        return aa+40*vv+400*pp
    return float(one(np.array([1.,0,0]),z)[0]),float(one(z,np.array([0,0,1.]))[2])
