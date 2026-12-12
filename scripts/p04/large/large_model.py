"""65 completed sensor ticks -> per-foot force and a bivariate duration distribution.
Both diagonal legs must clear a threshold for an entire interval, not just its end.
At durations 0,2,...,40 ms the targets use 1,11,...,201 samples at 5 kHz.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

HISTORY=65
WIDTH=768
HEADS=12
CATEGORIES=22  # 0: not supported now, 1: one point, ..., 21: 201 points or longer
PAIRS=((0,3),(1,2))
METHODS=('free','ordered')
PATCH=(16,16,16,4,4,4,2,1,1,1)
def lag_embedding():
    t=torch.tensor(PATCH,dtype=torch.float32).cumsum(0)-66.
    w=torch.exp(torch.arange(0,WIDTH,2)*(-math.log(1.e4)/WIDTH))
    a=t[:,None]*w
    return .2*torch.stack([a.sin(),a.cos()],-1).reshape(1,1,10,WIDTH)

class Block(nn.Module):
    def __init__(self,temporal):
        super().__init__()
        self.time=temporal
        self.n1=nn.LayerNorm(WIDTH)
        self.n2=nn.LayerNorm(WIDTH)
        self.qkv=nn.Linear(WIDTH,WIDTH*3)
        self.out=nn.Linear(WIDTH,WIDTH)
        self.ff=nn.Sequential(nn.Linear(WIDTH,WIDTH*3),nn.GELU(approximate='tanh'),nn.Linear(WIDTH*3,WIDTH))
    def forward(self,z):
        if not self.time:z=z.transpose(1,2)
        b,h,n,c=z.shape
        z=z.reshape(b*h,n,c)
        q,k,v=self.qkv(self.n1(z)).reshape(b*h,n,3,HEADS,c//HEADS).permute(2,0,3,1,4).unbind(0)
        h1=F.scaled_dot_product_attention(q,k,v,is_causal=self.time,dropout_p=0.)
        z=z+self.out(h1.transpose(1,2).reshape(b*h,n,c))
        z=z+self.ff(self.n2(z))
        z=z.reshape(b,h,n,c)
        return z if self.time else z.transpose(1,2)

def probabilities(logits,ordered):
    # Rows are the run length of the lower threshold; columns that of the higher.
    # This masks impossible cells before normalization, without future information.
    if ordered:
        a=torch.arange(CATEGORIES,device=logits.device)
        logits=logits.masked_fill(a[:,None]<a[None,:],-torch.inf)
    return logits.flatten(-2).softmax(-1).reshape_as(logits)

def tails(p):
    # [B,2 diagonals,2 thresholds,21 nested intervals]
    marg=torch.stack((p.sum(-1),p.sum(-2)),dim=2)
    return marg[...,1:].flip(-1).cumsum(-1).flip(-1)

class LargeForce(nn.Module):
    def __init__(self,method):
        super().__init__()
        if method not in METHODS:raise ValueError(method)
        self.method=method
        self.register_buffer('mean',torch.zeros(39))
        self.register_buffer('scale',torch.ones(39))
        self.register_buffer('pos',lag_embedding(),persistent=False)
        self.register_buffer('impossible',torch.triu(torch.ones(CATEGORIES,CATEGORIES,dtype=torch.bool),1),persistent=False)
        self.register_buffer('index',torch.tensor(PAIRS),persistent=False)
        self.leg=nn.Parameter(.08*torch.randn(1,4,1,WIDTH))
        self.slow=nn.Linear(192,WIDTH)
        self.mid=nn.Linear(48,WIDTH)
        self.pair=nn.Linear(24,WIDTH)
        self.fast=nn.Linear(24,WIDTH)
        self.blocks=nn.ModuleList(Block(x=='T') for x in 'TTSTTSTTSTTS')
        self.final=nn.LayerNorm(WIDTH)
        self.force=nn.Linear(WIDTH,5)
        # Pair features are invariant to which leg is named first. Position information
        # is preserved in each anatomical token before the shared readout.
        self.duration=nn.Sequential(nn.LayerNorm(2*WIDTH+2),nn.Linear(2*WIDTH+2,WIDTH),
                                    nn.GELU(approximate='tanh'),nn.Linear(WIDTH,CATEGORIES**2))
        for l in (self.force,self.duration[-1]):
            nn.init.normal_(l.weight,std=.004)
            nn.init.zeros_(l.bias)
    def encode(self,obs):
        b=obs.shape[0]
        x=((obs.float()-self.mean)/self.scale.clamp_min(1e-4)).clamp(-8.,8.)
        j=x[:,:,:36].reshape(b,HISTORY,3,4,3).permute(0,3,1,2,4).reshape(b,4,HISTORY,9)
        g=x[:,None,:,36:].expand(-1,4,-1,-1)
        s=torch.cat((j,g),-1)
        a=self.slow(s[:,:,:48].reshape(b,4,3,192))
        m=self.mid(s[:,:,48:60].reshape(b,4,3,48))
        c=self.pair(s[:,:,60:62].reshape(b,4,1,24))
        v=self.fast(torch.cat((s[:,:,62:],s[:,:,62:]-s[:,:,61:64]),-1))
        z=torch.cat((a,m,c,v),2)
        z=z+self.pos.to(z.dtype)+self.leg.to(z.dtype)
        for i,layer in enumerate(self.blocks):
            if i==11:z=z[:,:,-1:]
            z=layer(z)
        return self.final(z[:,:,0].float())
    def outputs(self,obs,pd):
        z=self.encode(obs);B=len(z)
        support=z[:,self.index]
        force=pd[:,self.index].float()/40.
        u=torch.cat((support,.0+force.unsqueeze(-1)),dim=-1)
        a,b=u.unbind(2)
        feat=torch.cat(((a+b)*.5,(a-b).abs()),-1)
        log=self.duration(feat).float().view(B,2,CATEGORIES,CATEGORIES)
        with torch.autocast(device_type=z.device.type,enabled=False):
            y=self.force(z.float())
            mid=3.*F.softplus((pd.float()+35.*y[...,0])/3.)
            low=(mid-12.*F.softplus(y[...,1])).clamp_min(0.)
            high=mid+12.*F.softplus(y[...,2])
            q=torch.stack((low,mid,high),-1)
        return q,y[...,3:].contiguous(),log
    def forward(self,obs,pd):
        q,l,_=self.outputs(obs,pd)
        return q,l
    def distribution(self,raw):
        logits=raw.masked_fill(self.impossible,-torch.inf) if self.method=='ordered' else raw
        return logits.flatten(-2).softmax(-1).reshape_as(raw)

def event_loss(model,logits,classes):
    # Both arms see the same labels and scored thresholds. The support of the
    # probability measure is the sole planned difference between the arms.
    scores=logits.masked_fill(model.impossible,-torch.inf) if model.method=='ordered' else logits
    logp=scores.flatten(-2).log_softmax(-1)
    labels=classes[:,:,0]*CATEGORIES+classes[:,:,1]
    nll=-logp.gather(-1,labels[...,None]).mean()
    cdf=tails(logp.exp().reshape_as(logits))
    t=torch.arange(1,CATEGORIES,device=scores.device)
    true=(classes[...,None]>=t).float()
    brier=(cdf-true).square().mean()
    end_brier=(cdf[...,-1]-true[...,-1]).square().mean()
    return nll,brier,end_brier
