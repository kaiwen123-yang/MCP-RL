"""Exact regularized state and action-conditional kernels, blocked only over genuine physical rows."""
import math
import time

import numpy as np
import torch


def tensor(x,device):
    return torch.as_tensor(np.ascontiguousarray(x),device=device)


def state_kernel(x,z):
    v=x@z.T
    v.mul_(-2.).add_(x.square().sum(1)[:,None]).add_(z.square().sum(1)[None,:])
    return v.clamp_min_(0).mul_(-.5/x.shape[1]).exp_()


def action_kernel(x,m,z,n):
    k=x@z.T
    k.mul_(-2.).add_(x.square().sum(1)[:,None]).add_(z.square().sum(1)[None,:])
    k.clamp_min_(0).mul_(-2./x.shape[1]).sub_((m[:,None]!=n[None,:]).to(k.dtype))
    return k.exp_()


def sync(device):
    if str(device).startswith("cuda"):torch.cuda.current_stream(device).synchronize()


class Models:
    def __init__(self,fold,device):
        self.device=device;self.x=tensor(fold["X"],device);self.a=tensor(fold["A"],device);self.mode=tensor(fold["M"],device)
        y=tensor(fold["Y"],device);n=len(self.x);k=torch.empty((2,n,n),device=device,dtype=torch.float32)
        # A row tile bounds temporary pairwise storage, while both actual kernels solve all 120 measured outputs together.
        tile=min(2048,n)
        for start in range(0,n,tile):
            idx=slice(start,start+tile)
            k[0,idx]=state_kernel(self.x[idx],self.x)
            k[1,idx]=k[0,idx]*action_kernel(self.a[idx],self.mode[idx],self.a,self.mode)
        k.diagonal(dim1=1,dim2=2).add_(.1)
        factors,info=torch.linalg.cholesky_ex(k)
        if int(info.max().item())!=0:raise ValueError(f"Unmodified registered ridge matrix is not positive definite ({info.tolist()})")
        self.alpha=torch.cholesky_solve(y.expand(2,-1,-1),factors)
        residual=k@self.alpha-y
        self.relative_residual=(torch.linalg.vector_norm(residual,dim=(1,2))/torch.linalg.vector_norm(y)).cpu().tolist()
        self.bytes_training_kernels=k.numel()*k.element_size();self.rows=n

    def predict(self,state,action,mode):
        if not len(state):return np.empty((2,0,120),np.float32)
        output=[]
        for start in range(0,len(state),2048):
            section=slice(start,start+2048)
            x=tensor(state[section],self.device);a=tensor(action[section],self.device);m=tensor(mode[section].astype(np.int64),self.device)
            k=state_kernel(x,self.x)
            value0=k@self.alpha[0]
            k.mul_(action_kernel(a,m,self.a,self.mode))
            output.append(torch.stack([value0,k@self.alpha[1]]).cpu().numpy())
        return np.concatenate(output,1)

    def save_arrays(self,fold):
        return dict(fit_state=fold["X"],fit_action=fold["A"],fit_mode=fold["M"],state_mean=fold["mean"],
                    state_scale=fold["scale"],alpha=self.alpha.cpu().numpy(),training_indices=fold["source_indices"])


def planned_bytes(n):
    return int(4*(6*n*n+4*min(n,2048)*n+1024*n)+96*1024**2)

