"""S7 additional controls. Original force modules stay immutable.

All three branches use roles, candidate configuration and the published
sample grid. No control authority, adaptive stopping or validation selection.
The independent arm changes the distribution of the latent paths, keeping
all weights shared and the conditional order in the terminal block intact.
"""
from p07.common import *
from p07 import force as ref, force_net as fn
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('independent', 'tiny', 'full')
STEPS, BATCH = ref.STEPS, ref.BATCH
REFERENCE = dict(fit='2f2503d15ae361aa629942b4c25fb1133328751afe9fb30adb253b3e1b88e66f',
                 decoder='1253fc9bf965bf0e8517962c8b36fbbf8ded323febc6b843386961c7e732c4fa',
                 encoder='5c65f7f81f5d99f2e76c31bf11c469aca9d7a04a382b0b1505de10fcfdd4cc91',
                 timing='af05e73ac9d89d3e568d3e9de5657efcc0f06c473235715605072c3d1d44b971')
ADAPT = dict(
    independent='same age last four blocks, independent timing and risk scenario indices with shared weights',
    tiny='six causal temporal convolution residuals from scratch; inherited normalization only, same decoder',
    full='all 12 age blocks, patch embeddings, leg and packet time features, final norm; unused P06 heads frozen')


def code():
    check(ref.code()==REFERENCE and (STEPS,BATCH,ref.PAIRS)==(2048,256,32),
          'different S7 source or budget')
    return dict(**REFERENCE,comparison=sha(__file__))


class CausalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.left = dilation*2
        self.temporal = nn.Conv1d(64,64,3,dilation=dilation)
        self.out = nn.Conv1d(64,64,1)

    def forward(self,x):
        # No normalization across sequence positions, no symmetric padding.
        return x+self.out(F.silu(self.temporal(F.pad(x,(self.left,0)))))


class TinyHistory(nn.Module):
    """Per-leg 65-tick causal TCN. The query decoder mixes the four legs."""
    def __init__(self, teacher):
        super().__init__()
        self.register_buffer('mean',teacher.mean.detach().clone())
        self.register_buffer('scale',teacher.scale.detach().clone())
        self.project = nn.Conv1d(14,64,1)
        self.leg = nn.Parameter(.08*torch.randn(1,4,64,1))
        self.blocks = nn.Sequential(*(CausalBlock(d) for d in (1,2,4,8,16,32)))
        self.final = nn.Sequential(nn.Linear(64,768),nn.LayerNorm(768))

    def encode(self,obs):
        b = len(obs)
        z = ((obs[:,:,:39].float()-self.mean)/self.scale.clamp_min(1e-4)).clamp(-8.,8.)
        joints = z[:,:,:36].reshape(b,65,3,4,3).permute(0,3,1,2,4).reshape(b,4,65,9)
        common = torch.cat((z[:,:,36:],obs[:,:,39:41]),-1)
        x = torch.cat((joints,common[:,None].expand(-1,4,-1,-1)),-1)
        x = self.project(x.reshape(b*4,65,14).transpose(1,2))
        x = x.view(b,4,64,65)+self.leg.to(x.dtype)
        h = self.blocks(x.reshape(b*4,64,65))
        return self.final(h[:,:,-1].float().reshape(b,4,64)).float()


def product(y, events_only=False):
    """Independent draws i and j with probability w_i*w_j.

    Timing uses component i. Old-foot hazards, loads and burden use j.
    The two hazards still distinguish blocks with and without takeover.
    Cross-products introduce no trainable weights or additional observations.
    """
    logw = y['logw']
    n,k = logw.shape
    out = {'logw': (logw[:,:,None]+logw[:,None,:]).flatten(1)}
    fields = ('wait','hit','risk') if events_only else tuple(x for x in y if x!='logw')
    for name in fields:
        x = y[name]
        z = x[:,:,None] if name in ('wait','hit','logrun') else x[:,None]
        out[name] = z.expand(n,k,k,*x.shape[2:]).flatten(1,2)
    return out


class Comparison(fn.Forecast):
    def __init__(self,arm,actions,seed=None):
        check(arm in ARMS,'comparison arm')
        super().__init__('joint',actions)
        self.arm=arm
        # Initialize identically before replacing only the tiny trunk.
        if seed is not None:
            self.predecessor=ref.source(self,seed)
        if arm=='tiny':
            self.history=TinyHistory(self.history)
        if arm=='full':
            h=self.history
            h.leg.requires_grad_(True)
            for module in (h.slow,h.mid,h.pair,h.fast,h.blocks,h.stamp,h.final):
                module.requires_grad_(True)

    def query(self,*args):
        y=super().query(*args)
        # Training uses an algebraically equivalent factored likelihood
        # to keep the large trajectory auxiliaries at four components.
        if self.arm=='independent' and not self.training:
            return product(y)
        return y


def independent_objective(y,d):
    """Sum over all 4x4 products. Both index distributions are learned.

    At an observed terminal block e, L_ij = L_time_i * L_risk_j(e).
    For censored records the final factor is a survival factor. No extra
    pre-takeover risk is credited after confirmation in the same 2 ms block.
    """
    hit,wait,risk=y['hit'],y['wait'],y['risk']
    end,early,confirmed=d['end'],d['early'],d['confirmed']
    before=torch.where(early,d['first'],end)
    log_time=fn.gather_t(fn.exclusive(wait),end)+torch.where(
        confirmed[:,None],fn.gather_t(hit,end),fn.gather_t(wait,end))
    no_risk=F.logsigmoid(-risk[...,0])
    hazard=torch.where(((before==end)&confirmed)[:,None],
                       fn.gather_t(risk[...,1],before),fn.gather_t(risk[...,0],before))
    log_old=fn.gather_t(fn.exclusive(no_risk),before)+F.logsigmoid(
        torch.where(early[:,None],hazard,-hazard))

    ti=y['logw']+log_time
    ri=y['logw']+log_old
    nll=-(torch.logsumexp(ti,1)+torch.logsumexp(ri,1)).mean()
    # These are precisely the two marginals of the detached posterior on
    # the product. Using the old diagonal posterior would leak coupling.
    post_t=ti.detach().softmax(1)
    post_r=ri.detach().softmax(1)
    steps=torch.arange(1,fn.TICKS+1,device=hit.device)[None,:]
    reached=steps<=d['valid'][:,None]
    code=d['run'].long().clamp_min(0).add(9).div(10,rounding_mode='floor').clamp_max(20)
    lab=code[:,None,:,None].expand(-1,fn.MODES,-1,1)
    lp=y['logrun'].gather(-1,lab).squeeze(-1)-wait
    mask=(reached & (steps<end[:,None])).float()
    run_loss=-((lp*post_t[...,None]).sum(1)*mask).sum()/mask.sum().clamp_min(1.)
    curve=d['curve'].clamp_min(0.)
    err=((y['force']-curve[:,None])/80.).abs().mean(-1)
    ce=F.binary_cross_entropy_with_logits(y['contact'],
        (curve[:,None]>1.).float().expand_as(y['contact']),reduction='none').mean(-1)
    fm=reached.float()
    curve_loss=(((err+.35*ce)*post_r[...,None]).sum(1)*fm).sum()/fm.sum().clamp_min(1.)
    ok=d['mark_ok'].float()
    mark_loss=((fn.marks_loss(y['levels'],d['marks'])*post_r).sum(1)*ok).sum()/ok.sum().clamp_min(1.)
    pc,pr=fn.laws(product(y,events_only=True))
    tick=(d['horizon']-1)[:,None]
    qc=pc.cumsum(-1).gather(1,tick).squeeze(1)
    qr=pr.cumsum(-1).gather(1,tick).squeeze(1)
    wc=d['full'].float()
    wr=(d['full']|early).float()
    brier=((qc-confirmed.float()).square()*wc).sum()/wc.sum().clamp_min(1.)
    brier=brier+((qr-early.float()).square()*wr).sum()/wr.sum().clamp_min(1.)
    loss=nll+.18*run_loss+1.5*curve_loss+2.*mark_loss+.5*brier
    return loss,torch.stack([loss,nll,run_loss,curve_loss,mark_loss,brier]).detach()


def load(path,device='cpu'):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    cfg=saved['config']
    check(saved['step']==cfg['steps']==STEPS and cfg['code']==code(),'comparison source binding')
    net=Comparison(cfg['arm'],len(cfg['corpus']['actions']))
    net.load_state_dict(saved['model'],strict=True)
    return net.to(device).eval(),cfg


def parameter_groups(net):
    trunk=[];head=[]
    for name,p in net.named_parameters():
        if p.requires_grad:
            (trunk if name.startswith('history.') else head).append(p)
    return trunk,head


def trunk_norm(net):
    if net.arm=='tiny':
        return float(net.history.blocks[-1].temporal.weight.grad.norm())
    return float(net.history.blocks[-1].qkv.weight.grad.norm())


def update(net,z,n,objective,opt,params,step,trunk_rate,device):
    """The production update path also exercised by the CPU integration test."""
    factor=min(step/96.,1.)*(.1+.45*(1.+math.cos(math.pi*step/STEPS)))
    for group,lr in zip(opt.param_groups,(trunk_rate,2.e-4)):
        group['lr']=factor*lr
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device,dtype=torch.bfloat16):
        y=net(*(z[k] for k in ref.INPUTS))
    loss,terms=objective(y,z)
    effect=ref.pair_loss(y,z,n)
    total=loss+.40*effect
    total.backward()
    gn=torch.nn.utils.clip_grad_norm_(params,1.,foreach=True)
    probe={}
    if step in (1,STEPS):
        probe['decoder']=net.path[-1].weight
        if net.arm=='tiny':
            probe['encoder']=net.history.blocks[-1].temporal.weight
        else:
            probe['encoder']=net.history.blocks[-1].qkv.weight
        if net.arm=='full':
            probe['first_block']=net.history.blocks[0].qkv.weight
        before={k:p.detach().clone() for k,p in probe.items()}
    opt.step()
    audit={}
    if probe:
        for name,p in probe.items():
            delta=float((p.detach()-before[name]).abs().max())
            check(math.isfinite(delta) and delta>0.,name+' had no finite update')
            audit[name+'_max_delta']=delta
        counters=torch.stack([opt.state[p]['step'] for p in params])
        check(bool((counters==step).all()),'missing optimizer steps')
        audit.update(optimizer_steps=step,optimizer_tensors=len(params),
                     trunk_gradient=trunk_norm(net),plan_gradient=float(net.plan[0].weight.grad.norm()),
                     role_gradient=float(net.roles[0].weight.grad.norm()))
    return torch.cat((terms,torch.stack((effect.detach(),total.detach(),gn.detach())))),audit


def train(out,rev,arm,seed):
    check(arm in ARMS and seed in ref.AGE and torch.cuda.is_bf16_supported(),'registered BF16 comparison')
    identity=code()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    put(out/'live.json',dict(at=now(),phase='loading',step=0))
    d,a,ids,pairs,stats=ref.data('cuda')
    grid,n=ref.sample_grid(ids[0],pairs[0],seed)
    torch.manual_seed(50800+seed)
    net=Comparison(arm,d['action'].shape[1],seed)
    acts=a['action'][ids[0]]
    net.centre.copy_(torch.from_numpy(acts.mean(0)))
    net.scale.copy_(torch.from_numpy(acts.std(0).clip(.15)))
    trunk_rate=2.e-4 if arm=='tiny' else 7.e-6
    objective=independent_objective if arm=='independent' else fn.objective
    cfg=dict(arm=arm,seed=seed,source=rev,at=now(),steps=STEPS,batch=BATCH,
             examples=STEPS*BATCH,paired_rows=2*n,initial=ref.digest(net),
             schedule=hashlib.sha256(grid.tobytes()).hexdigest(),corpus=stats,
             parent_checkpoint=net.predecessor,code=identity,selection='final-only',
             parameters=sum(p.numel()for p in net.parameters()),
             trainable=sum(p.numel()for p in net.parameters()if p.requires_grad),
             adaptation=ADAPT[arm],initial_trunk_lr=trunk_rate,initial_head_lr=2.e-4,
             inputs='65 received packets, timing features, PD9 latest, roles, declared candidate, elapsed offset',
             reference='S7 joint of the same seed. Same batches, losses, budget and action permissions.',
             risk='Old foot >180 N strictly before 40 ms assigned takeover, horizon lift+450 ms',
             closed_loop=False,simulation_only=True)
    put(out/'start.json',cfg)
    idx=torch.from_numpy(grid).cuda()
    net=net.cuda().train()
    trunk,head=parameter_groups(net)
    opt=torch.optim.AdamW([{'params':trunk},{'params':head}],betas=(.9,.98),
                          weight_decay=.01,eps=1e-8,fused=True)
    probes=(net.history.blocks[-1].temporal.weight if arm=='tiny' else net.history.blocks[-1].qkv.weight,net.slot.weight)
    initial=[p.detach().clone() for p in probes]
    logs=[]
    t0=time.monotonic()
    with (out/'progress.jsonl').open('x',encoding='utf8') as log:
        for step in range(1,STEPS+1):
            z={k:v.index_select(0,idx[step-1])for k,v in d.items()}
            terms,audit=update(net,z,n,objective,opt,trunk+head,step,trunk_rate,'cuda')
            logs.append(terms)
            if step in (1,4,16,32) or step%64==0 or step==STEPS:
                values=torch.stack(logs).mean(0).tolist()
                check(np.isfinite(values).all(),'non-finite loss')
                elapsed=time.monotonic()-t0
                deltas=[float((p.detach()-v).abs().max()) for p,v in zip(probes,initial)]
                check(min(deltas)>0 and np.isfinite(deltas).all() and
                      all(int(opt.state[p]['step'].item())==step for p in probes),'stale update')
                row=dict(at=now(),step=step,elapsed_s=elapsed,samples_s=step*BATCH/elapsed,
                         phase='training',optimizer_steps=step,trunk_delta=deltas[0],decoder_delta=deltas[1],
                         reserved=torch.cuda.max_memory_reserved()/1048576,
                         allocated=torch.cuda.max_memory_allocated()/1048576,
                         trunk_lr=opt.param_groups[0]['lr'],head_lr=opt.param_groups[1]['lr'])
                row.update(zip(('base_loss','event_nll','run_ce','force_loss','mark_loss','brier',
                                'effect_loss','loss','gradient_norm'),values))
                row.update(audit)
                log.write(json.dumps(row,allow_nan=False)+'\n')
                log.flush();put(out/'live.json',row);print(row,flush=True)
                logs.clear()
    net.eval()
    final_hash=ref.digest(net)
    check(final_hash!=cfg['initial'] and row['optimizer_steps']==STEPS,'unverified optimization')
    f=out/'weights.pt'
    temp=f.with_suffix('.partial')
    torch.save(dict(config=cfg,step=STEPS,model=net.state_dict()),temp)
    temp.replace(f)
    probe=ref.inputs(d,idx[0,:16])
    with torch.inference_mode():
        expected=net(*probe)
    del opt,net,head,trunk,z,probes,initial
    torch.cuda.empty_cache()
    model,cfg2=load(f,'cuda')
    check(cfg2==cfg and ref.digest(model)==final_hash,'reload weights')
    with torch.inference_mode():
        actual=model(*probe)
        check(all(torch.equal(expected[k],actual[k])for k in expected),'FP32 roundtrip')
    put(out/'live.json',dict(at=now(),step=STEPS,phase='offline evaluation'))
    v=ref.predict(model,d)
    if arm=='independent':
        check(np.allclose(v['p_risk'],v['p_risk_redraw'],atol=2.e-5),
              'product-risk identity')
    ref.save_predictions(out/'predictions.npz',v,a)
    evaluation={}
    for name,ix,p in zip(ref.SPLITS,ids,pairs):
        parents={str(k):ref.scores(v,a,ix[a['parent'][ix]==k])for k in sorted(set(a['parent'][ix]))}
        by_offset={str(int(k)):ref.scores(v,a,ix[a['offset_ms'][ix]==k]) for k in (0,50,100,150)}
        evaluation[name]=dict(overall=ref.scores(v,a,ix),by_parent=parents,by_offset=by_offset,
                              paired=ref.contrasts(v,a,p))
    put(out/'evaluation.json',dict(at=now(),metrics=evaluation,checkpoint=sha(f),
        units='force N; impulse N s; timing ms; 2 ms block means for force curves',
        clock='First confirmation bin. In the confirmation bin, count an old-foot crossing strictly before confirmation only.',
        marks='Weighted summaries of individual component quantile estimates; not mixture quantiles.',
        latent=ADAPT[arm],redraw='For independent, analytic redraw must reproduce the trained product law.',
        pairing='Matched-prefix observed configurations. Descriptive comparisons, not randomized effects or independent trials.',
        limitations='Prior simulation trajectories, no control. Tiny has no age backbone pretraining and a higher trunk rate; this is a lightweight package comparison.'))
    summary={name:dict(**evaluation[name]['overall'],paired=evaluation[name]['paired'])for name in ref.SPLITS}
    put(out/'live.json',dict(at=now(),step=STEPS,phase='complete',result=summary['test']))
    return dict(ok=True,arm=arm,seed=seed,steps=STEPS,roundtrip=True,weight_digest=final_hash,source_checkpoint=ref.AGE[seed],
                config=cfg,final=row,optimizer_steps=row['optimizer_steps'],weights_changed=True,
                checkpoint=sha(f),prediction_sha=sha(out/'predictions.npz'),
                summary=summary,peak_reserved_mib=torch.cuda.max_memory_reserved()/1048576,
                closed_loop=False,simulation_steps=0)


if __name__=='__main__':
    arm,s=sys.argv[1:]
    run(f'compare-{arm}-{s}',train,arm,int(s))
