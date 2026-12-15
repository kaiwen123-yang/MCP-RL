"""Pairwise residual prediction on top of the full J6 telemetry transformer."""
from p07 import comparison as c, force as f, force_net as fn
from p07.common import check
from .contrast_data import NPAIR
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Contrast(c.Comparison):
    """Shared action potentials, symmetric gate. Labels stay outside forward."""
    def __init__(self,arm,n_action,seed=None):
        super().__init__('full',n_action,seed)
        self.variant = arm
        self.has_delta = arm in ('delta','joint')
        self.context = nn.Sequential(nn.Linear(2*768+8,192),nn.LayerNorm(192),nn.SiLU())
        self.combine = nn.Sequential(nn.Linear(384,192),nn.SiLU(),nn.Linear(192,96),nn.LayerNorm(96))
        self.potential = nn.Linear(96,2,bias=False)
        self.separate = nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Linear(96,1))
        for module in (self.context,self.combine,self.potential):
            module.requires_grad_(self.has_delta)
        self.separate.requires_grad_(arm=='joint')

    def forward(self,x,pd,role,action,offset):
        h = self.encode(x)
        y = self.query(h,pd,role,action,offset)
        if self.has_delta:
            r = role.float()
            z = self.context(torch.cat([h.mean(1),((2*r-1).unsqueeze(-1)*h).mean(1),
                                        (pd.float()/100.).clamp(-3,3),r],1))
            a = ((action-self.centre)/self.scale).clamp(-6.,6.)
            plan = self.plan(torch.cat((a,offset[:,None].float()/150.),1))
            y['pair_token'] = self.combine(torch.cat([z,plan],-1))
        return y

    def contrast(self,y,n):
        # Units: [10 N, 0.06 N s]. Reversing both inputs negates the
        # prediction exactly. Repeating the same input gives zero by construction.
        m = 2*n
        mid = (y['logw'][:m].exp()[:,:,None]*y['levels'][:m,:,:,1]).sum(1)
        base = (mid[::2]-mid[1::2])*mid.new_tensor([18.,10.])
        raw = base
        logit = None
        if self.has_delta:
            tokens = y['pair_token'][:m].float()
            left,right = tokens[::2],tokens[1::2]
            raw = base + self.potential(left-right)
            if self.variant=='joint':
                logit = self.separate(torch.cat([.5*(left+right),(left-right).abs()],1))
        value = raw if logit is None else raw*logit.sigmoid()
        return value,base,logit


def model(arm,seed,a,ids):
    torch.manual_seed(50800+seed)
    net = Contrast(arm,a['action'].shape[1],seed)
    actions = a['action'][ids[0]]
    net.centre.copy_(torch.from_numpy(actions.mean(0)))
    net.scale.copy_(torch.from_numpy(actions.std(0).clip(.15)))
    return net


def target(net,n=NPAIR):
    def objective(y,z):
        loss,terms = fn.objective(y,z)
        value,base,logit = net.contrast(y,n)
        cut = n//3
        marks = z['marks'][:2*n]
        actual = (marks[::2]-marks[1::2])*marks.new_tensor([18.,10.])
        # Subsets are scheduled externally, never input to the model.
        null = F.smooth_l1_loss(base[:cut],torch.zeros_like(base[:cut]),beta=.05)
        diff = F.smooth_l1_loss(value,actual,beta=.25)
        rank = F.binary_cross_entropy_with_logits((3*value).clamp(-25.,25.),
                                                   (3*actual).clamp(-20.,20.).sigmoid())
        gate = loss.new_zeros(())
        if net.variant in ('null','joint'):
            loss = loss+.35*null
        if net.has_delta:
            loss = loss+.35*diff+.25*rank
        if logit is not None:
            # Equal class contribution despite 1:2 sampling. The sigmoid is
            # a shrinkage gate, not a calibrated population probability.
            gate = .5*(F.softplus(logit[:cut]).mean()+F.softplus(-logit[cut:]).mean())
            loss = loss+.25*gate
        return loss,torch.cat([terms,torch.stack([null,diff,rank,gate]).detach()])
    return objective


def step_proof(net,before,step,opt):
    params = [net.history.blocks[0].qkv.weight,net.history.blocks[-1].qkv.weight,net.slot.weight]
    if net.has_delta:
        params.append(net.potential.weight)
    if net.variant=='joint':
        params.append(net.separate[-1].weight)
    if before is None:
        return [p.detach().clone() for p in params]
    delta = [float((p.detach()-v).abs().max()) for p,v in zip(params,before)]
    check(min(delta)>0. and np.isfinite(delta).all() and
          all(int(opt.state[p]['step'].item())==step for p in params),'missing parameter change')
    return delta
