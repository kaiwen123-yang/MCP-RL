"""Block-diagonal WBC programs with thousands of different action/material/phase RHS per real state."""
import numpy as np
import torch
from common import CFG,TAU
from system import rates

PHASE=np.array(CFG['phase_s'])
RATE=np.asarray([rates(None,x) for x in PHASE])
RANGES=np.array([.022,.015,.004,.020])
RNG=120162
def sobol():
    x=torch.quasirandom.SobolEngine(4,scramble=True,seed=RNG).draw(CFG['sobol_per_moving_chart']).double().numpy()*2.-1.
    moving=x*RANGES+[0,0,0,.070]
    h=np.zeros((CFG['sobol_per_hold_chart'],4));h[:,3]=.075+.025*x[:len(h),3]
    return np.concatenate((moving,h,moving)),np.r_[np.zeros(len(x),int),np.ones(len(h),int),np.full(len(x),2)]


def tensor(x,device):
    return torch.as_tensor(np.ascontiguousarray(x),device=device,dtype=torch.float64)
def stack(rows,names,device):
    return {k:tensor(np.stack([s[k] for s in rows]),device) for k in names}


def inputs(rows,factors,device):
    data=stack(rows,('base','rotation','com_velocity','nominal_feet','feet','clock','component','grid','memory','spectrum',
        'calibr_rmse','issued','issued_mode','other_action','other_mode','q_joint','v_joint','required_wrench','tau_total'),device)
    fac=stack(factors,('z0','T','B','low','high','scales','Minv','bias','gain','force_gain','cmd','cmd_bias',
                       'Fref','constant_violation'),device)
    return data,fac


def pool_actions(data,device):
    base,mode=sobol();b=len(data['issued'])
    a=tensor(base,device)[None].expand(b,-1,-1)
    mode=tensor(mode,device)[None].expand(b,-1)
    return torch.cat([data['issued'][:,None],data['other_action'][:,None],a],dim=1),torch.cat(
        [data['issued_mode'][:,None],data['other_mode'][:,None],mode],dim=1).long()


def geometry(s,a,mode,device):
    b,n,_=a.shape;ids=s['component'].long()
    by=torch.arange(b,device=device)[:,None]
    frame=s['rotation'][:,:2,0]
    frame=frame/torch.linalg.vector_norm(frame,dim=-1,keepdim=True)
    side=torch.stack([-frame[:,1],frame[:,0]],dim=-1)
    vel=s['com_velocity'][:,:2]
    nominal=s['nominal_feet'][by,ids,:2][:,None]+(.35+a[:,:,3,None,None])*vel[:,None,None,:]
    signed=torch.where(ids%2==0,1.,-1.).to(a)
    shift=torch.stack([a[:,:,0,None].expand(-1,-1,2),a[:,:,1,None]*signed[:,None]],dim=-1)
    target=tensor([1.21,-.13],device)
    diff=target-nominal
    dv=torch.stack(((diff*frame[:,None,None]).sum(-1),(diff*side[:,None,None]).sum(-1)),dim=-1)
    margin=(np.sqrt(.001)/2+.01)*(frame.abs().sum(-1))
    reach=(dv.abs()<=tensor([.022,.015],device)+margin[:,None,None,None]).all(-1)&(ids[:,None]%2==1)
    shift=shift+dv*((mode[:,:,None]==2)&reach)[:,:,:,None]
    lim=tensor([.022,.015],device)
    shift=torch.maximum(torch.minimum(shift,lim),-lim)
    delta=frame[:,None,None]*shift[:,:,:,0,None]+side[:,None,None]*shift[:,:,:,1,None]
    pos=nominal+delta
    hold=mode==1
    pos=torch.where(hold[:,:,None,None],s['feet'][by,ids,:2][:,None],pos)
    delta=torch.where(hold[:,:,None,None],torch.zeros_like(delta),delta)
    return pos,delta,reach,ids


def material(s,pos,ids,a,mode,device):
    # Exact finite square-sole area for nine intersecting cells, evaluated from
    # the last measured bearing indentation/age; no future true e/q enters the packet.
    b,n,_,_=pos.shape
    half=np.sqrt(.001)/2;cell=.02
    ix=torch.arange(3,device=device)
    off=torch.cartesian_prod(ix,ix)
    corners=torch.floor((pos-half)/cell).long()[:,:,:,None,:]+off
    low=corners.to(pos)*cell
    area=(torch.minimum(pos[:,:,:,None,:]+half,low+cell)-torch.maximum(pos[:,:,:,None,:]-half,low)).clamp_min(0).prod(-1)/.001
    bb=torch.arange(b,device=device)[:,None];g=s['grid'][bb,ids].long()
    gi=corners-g[:,None,:,None,:]+4
    valid=((gi>=0)&(gi<9)).all(-1)
    loc=(gi[...,0]*9+gi[...,1]).clamp(0,80)
    bank=s['memory'][bb,ids]
    rec=bank[torch.arange(b,device=device)[:,None,None,None],torch.arange(2,device=device)[None,None,:,None],loc]
    known=(rec[...,2]>0)&valid
    e=rec[...,0]*known
    age=(s['clock'][:,None,None,None]-rec[...,1]).clamp_min(0)
    tau=tensor(TAU,device)
    delay=a[:,:,3]
    look=delay+.20
    spectrum=s['spectrum'];alpha=tau/(tau+delay[:,:,None]);cw=spectrum[:,None,1:]*alpha
    k=spectrum[:,0,None]+cw.sum(-1)
    attenuation=torch.exp(-(age+look[:,:,None,None])[...,None]/tau)
    free=e*(attenuation*cw[:,:,None,None,:]).sum(-1)/k[:,:,None,None]
    depth=.0004
    # [candidate, foot, visibility, scenario]. Scenario settings affect only predicted response.
    response=(area*(depth-free).clamp_min(0)).sum(-1)*k[:,:,None]*500.
    virgin=(area*depth).sum(-1)*k[:,:,None]*500.
    soft=(pos[...,0]>=.8+half)&(pos[...,0]<=2.2-half)&(pos[...,1].abs()<=.6-half)
    scale=tensor(CFG['scenario_scales'],device)
    force=torch.stack((response,virgin),dim=-1)[:,:,:,:,None]*scale
    free_depth=torch.stack(((area*free).sum(-1),torch.zeros_like(virgin)),dim=-1)[:,:,:,:,None]
    free_depth=free_depth*soft[:,:,:,None,None]
    far_out=(area*(~valid)).sum(-1)
    return force,free_depth,soft,far_out,(area*known).sum(-1),(area*known*(rec[...,2]!=ids[:,None,:,None]+1)).sum(-1)


def targets(s,fac,a,mode,device,chart):
    pos,shift,reachable,ids=geometry(s,a,mode,device)
    f,free,soft,outside,seen,cross=material(s,pos,ids,a,mode,device)
    b,n=a.shape[:2];rate=tensor(RATE,device)
    mask=torch.arange(4,device=device)==ids[:,:,None]
    # [B,N,visibility,scenario,phase,feet,xyz]
    force_ref=(s['required_wrench'][:,2]/4).clamp_min(1.)
    force_risk=torch.where(soft[:,:,:,None,None],(f-force_ref[:,None,None,None,None])/
             torch.maximum(s['calibr_rmse'],torch.full_like(s['calibr_rmse'],40.))[:,None,None,None,None],0.)
    v=s['com_velocity'][:,0]
    reach_loss=(((shift[:,:,:,0]-.065*v[:,None,None])/.022)**2+(.22*shift[:,:,:,1]/.015)**2).mean(2)
    map_loss=((torch.linalg.vector_norm(pos-tensor([1.21,-.13],device),dim=-1)/.022).square()*
              reachable*(ids[:,None]==3)).mean(2)*.45**2
    duration_cost=(a[:,:,3]-.070).square()/.020**2*.02+((mode==1)*(.35*v[:,None].abs()/.25)).square()
    basecost=reach_loss+map_loss+duration_cost+(.15*a[:,:,2]/.004).square()
    candidate_cost=basecost[:,:,None,None]+.16*force_risk.square().mean(2)
    xyz=torch.zeros((b,n,2,3,3,2,3),device=device,dtype=a.dtype)
    if chart=='release':
        horizontal=shift[:,:,None,None,None,:,:]*rate[None,None,None,None,:,0,None,None]
        xyz[...,:2]=horizontal
        a_z=a[:,:,2,None,None,None,None]*rate[:,1][None,None,None,None,:,None]
        f_z=free.permute(0,1,3,4,2).unsqueeze(4)
        xyz[...,2]=a_z-f_z*rate[:,0][None,None,None,None,:,None]
    else:
        # Existing-stance geometry: only causal surface-normal reference is modulated,
        # the source (observed) contact set and the true material load cap remain fixed.
        xyz[...,2]=(-100.*free.permute(0,1,3,4,2)).unsqueeze(4)
    allfeet=torch.einsum('bnvsplk,blj->bnvspjk',xyz,mask.to(a)).reshape(b,n,2,3,3,12)
    # For the plane held at the measured configuration an opposite support topology
    # is assembled separately. The unperturbed first column validates the native QP.
    dq=allfeet.reshape(b,-1,12).transpose(1,2).contiguous()
    g=fac['bias'].unsqueeze(-1)+fac['gain']@dq
    return torch.cat((fac['bias'].unsqueeze(-1),g),dim=-1),candidate_cost,outside.max(dim=2).values,seen.mean(2),cross.mean(2)


def project(fac,drive,iters):
    B=fac['B'];bt=B.transpose(1,2);rho=CFG['rho']
    low=fac['low'].unsqueeze(-1);high=fac['high'].unsqueeze(-1)
    y=drive
    mapped=B@y;z=torch.maximum(low,torch.minimum(high,mapped));dual=mapped-z
    for _ in range(iters):
        y=fac['Minv']@(drive+rho*(bt@(z-dual)))
        mapped=B@y
        nxt=torch.maximum(low,torch.minimum(high,mapped+dual))
        dual=mapped+dual-nxt;z=nxt
    err=((mapped-high).clamp_min(0.)+(low-mapped).clamp_min(0.))*fac['scales'].unsqueeze(-1)
    violation=torch.maximum(err.amax(1),fac['constant_violation'][:,None])
    return y,violation


def sweep(rows,factors,device,chart,budget=None):
    s,fac=inputs(rows,factors,device)
    a,mode=pool_actions(s,device)
    if budget is not None:
        a=a[:,:budget];mode=mode[:,:budget]
    g,cost,outside,seen,cross=targets(s,fac,a,mode,device,chart)
    y,violation=project(fac,g,CFG['admm_steps'])
    return finish(s,fac,a,mode,g,cost,outside,seen,cross,y,violation)


def finish(s,fac,a,mode,g,cost,outside,seen,cross,y,violation):
    sol=fac['z0'].unsqueeze(-1)+fac['T']@y
    cmd=(fac['cmd']@sol+fac['cmd_bias'][:,:,None]+5*s['v_joint'][:,:,None])/60+s['q_joint'][:,:,None]
    d=(g-y).square().sum(1)
    b,n=mode.shape
    shape=(b,n,2,3,3)
    dv=d[:,1:].reshape(shape)
    vio=violation[:,1:].reshape(shape)
    # Feasibility is subsequently certified in original coordinates. Distances
    # are retained for all attempts independent of this target-level comparison.
    score=cost+dv.mean(-1)/100.
    return dict(score=score.detach().cpu().numpy(),geometry_cost=cost.detach().cpu().numpy(),
      violation=vio.amax(-1).detach().cpu().numpy(),all_native=sol[:,:,0].detach().cpu().numpy(),
      native_command=cmd[:,:,0].detach().cpu().numpy(),native_violation=violation[:,0].detach().cpu().numpy(),
      observed_force=sol[:,18:,1:1+2*18].reshape(b,12,2,2,3,3).detach().cpu().numpy(),
      observed_command=cmd[:,:,1:1+2*18].reshape(b,12,2,2,3,3).detach().cpu().numpy(),
      outside=outside.detach().cpu().numpy(),seen=seen.detach().cpu().numpy(),cross=cross.detach().cpu().numpy(),
      actions=a.detach().cpu().numpy(),modes=mode.detach().cpu().numpy(),attempts=b*(1+n*18))
