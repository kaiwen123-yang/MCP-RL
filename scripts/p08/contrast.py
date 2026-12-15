"""P08 paired execution study. W61 GPU worker, no commands or simulated steps."""
from p07.common import W, ROOT, check, revision, put, sha, now
import os
import time
import sys
import json
import traceback
import hashlib
import numpy as np
import torch
from p07 import wide, augment as aug, comparison as c, force as f, corpus
from . import contrast_data as cd, contrast_net as cn, contrast_eval as ce


def code():
    return dict(worker=sha(__file__),labels=sha(cd.__file__),network=sha(cn.__file__),
                evaluation=sha(ce.__file__),prefix=sha(corpus.__file__),full=wide.code())


def restore(path,device='cuda'):
    ck = torch.load(path,map_location='cpu',weights_only=True)
    cfg = ck['config']
    check(ck['step']==cd.STEPS and cfg['arm'] in cd.ARMS and cfg['code']==code(),'checkpoint identity')
    net = cn.Contrast(cfg['arm'],len(cfg['corpus']['actions']))
    net.load_state_dict(ck['model'],strict=True)
    return net.to(device).eval(),cfg


@torch.inference_mode()
def readout(net,args):
    y = net(*args)
    value,base,logit = net.contrast(y,len(args[0])//2)
    y.update(paired=value,raw_pair=base)
    if logit is not None:
        y['logit'] = logit
    return y


def train(out,rev,arm,seed):
    check(arm in cd.ARMS and seed in cd.SEEDS and torch.cuda.is_bf16_supported(),'registered BF16 fit')
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    put(out/'live.json',dict(phase='loading',step=0,at=now()))
    d,a,ids,pairs,stats = f.data('cuda')
    bank = aug.pool('cuda')
    check(bank['original']==stats['dataset'] and bank['n']==len(d['x']),'augmented history binding')
    labels,strata = cd.audit(a,pairs[0],stats,bank)
    check(strata['fingerprint']=='90f96fca84186d92635ae9c5f55518ee1183173152a631c527966f5f9cbb8090',
          'J6 verified train command labels')
    ix,noise = cd.schedule(a,ids[0],pairs[0],labels,seed)
    net = cn.model(arm,seed,a,ids)
    cfg = dict(arm=arm,seed=seed,source=rev,time=now(),code=code(),initial=f.digest(net),
        steps=cd.STEPS,batch=cd.BATCH,pairs_per_batch=cd.NPAIR,samples=cd.STEPS*cd.BATCH,
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        schedule=hashlib.sha256(ix.tobytes()).hexdigest(),delay_samples=hashlib.sha256(noise.tobytes()).hexdigest(),
        corpus=stats,packets=bank['past_sha'],predecessor=net.predecessor,strata=strata,
        exposures='64 verified null, 64 command divergence below 1 N and 64 at least 1 N per batch. Uniform group within stratum. 1152 single rows.',
        input='Only the first 5 public S7 query fields. Same 81-packet history and same delay augmentation per pair.',
        target='Future commands and pre-confirmation marks supervise training pairs only. Retain mixed-delay S7 full trunk and forecast loss.',
        selection='2048 fixed updates, no validation or held-out selection. P06 age initialization, not a new external split.',
        design=dict(ref='full baseline',null='baseline plus verified-null shrinkage',
                    delta='antisymmetric residual and pairwise ranking',
                    joint='delta plus null and symmetric execution gate. Combined treatment, not a gate-only comparison.'),
        closed_loop=False)
    put(out/'start.json',cfg)
    grid = torch.from_numpy(ix).cuda()
    delays = torch.from_numpy(noise).cuda()
    del ix,noise
    net = net.cuda().train()
    trunk,head = c.parameter_groups(net)
    opt = torch.optim.AdamW([{'params':trunk},{'params':head}],betas=(.9,.98),weight_decay=.01,eps=1.e-8,fused=True)
    initial = cn.step_proof(net,None,0,opt)
    objective = cn.target(net)
    t0 = time.monotonic()
    logs = []
    with (out/'progress.jsonl').open('x') as log:
        for j in range(cd.STEPS):
            step = j+1
            z = wide.prepare(d,bank,grid[j],delays[j],'mixed')
            if j==0:
                m = 2*cd.NPAIR
                check(all(torch.equal(z[k][:m:2],z[k][1:m:2]) for k in ('x','pd','role','offset')),
                      'perturbed pair history')
                check(torch.equal(z['marks'][:m//3:2],z['marks'][1:m//3:2]),'verified null marks')
            terms,audit = c.update(net,z,cd.NPAIR,objective,opt,trunk+head,step,7.e-6,'cuda')
            logs.append(terms)
            if step in (1,2,4,8,16) or step%32==0 or step==cd.STEPS:
                values = torch.stack(logs).mean(0).tolist()
                check(np.isfinite(values).all(),'nonfinite training loss or norm')
                changes = cn.step_proof(net,initial,step,opt)
                elapsed = time.monotonic()-t0
                row = dict(phase='training',at=now(),step=step,optimizer_steps=step,arm=arm,seed=seed,
                           source=rev,elapsed_s=elapsed,samples_s=step*cd.BATCH/elapsed,
                           base_loss=values[0],null_loss=values[6],difference_loss=values[7],
                           rank_loss=values[8],gate_loss=values[9],total=values[-2],grad_norm=values[-1],
                           block_deltas=changes,audit=audit,reserved=torch.cuda.max_memory_reserved()/2**20,
                           allocated=torch.cuda.max_memory_allocated()/2**20)
                log.write(json.dumps(row,allow_nan=False)+'\n')
                log.flush()
                os.fsync(log.fileno())
                put(out/'live.json',row)
                print(row,flush=True)
                logs.clear()
    check(all(int(opt.state[p]['step'].item())==cd.STEPS for p in trunk+head),'optimizer updates')
    digest = f.digest(net)
    check(digest!=cfg['initial'],'frozen weights')
    tmp,wf = out/'pending.pt',out/'weights.pt'
    torch.save(dict(model=net.state_dict(),step=cd.STEPS,config=cfg),tmp)
    tmp.replace(wf)
    args = tuple(z[k][:16].clone() for k in f.INPUTS)
    expected = readout(net.eval(),args)
    del objective,net,opt,trunk,head,z,initial,grid,delays
    torch.cuda.empty_cache()
    net,cfg2 = restore(wf)
    check(cfg2==cfg and f.digest(net)==digest,'reloaded model')
    actual = readout(net,args)
    check(set(actual)==set(expected) and all(torch.equal(actual[k],v) for k,v in expected.items()),
          'FP32 readback')
    put(out/'live.json',dict(row,phase='scoring'))
    test,stress = wide.evaluate(net,out,arm,d,a,ids,pairs,bank)
    pair_scores = ce.evaluate(net,out,d,a,ids,pairs,stats,bank,labels,strata)
    put(out/'live.json',dict(row,phase='done'))
    return dict(ok=True,arm=arm,seed=seed,source=rev,status='trained',blocked=False,config=cfg,final=row,
                optimizer_steps=cd.STEPS,checkpoint=sha(wf),roundtrip=True,weight_digest=digest,
                test=test,stress=stress,pair_scores=pair_scores,simulation_steps=0,closed_loop=False)


def main(job,arm,seed):
    rev = revision()
    check(os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0' and ROOT.name=='MCP-RL-p04-'+rev[:12]
          and job.startswith('P04-dev-P8-') and job.endswith(f'-{arm}-{seed}') and '/' not in job
          and (W/(job+'.issued')).read_text().strip()==rev,'frozen assignment')
    out = W/job
    out.mkdir(exist_ok=False)
    try:
        result = train(out,rev,arm,seed)
        result['files'] = {p.name:sha(p) for p in out.iterdir() if p.is_file()}
    except Exception:
        err = traceback.format_exc()
        print(err,flush=True)
        result = dict(ok=False,status='technical_error',blocked=True,error=err)
    result.update(id=job,source=rev,physical=0,positions=0,finished=now(),deadline=None,
                  wall_deadline_enabled=False,kill_on_conversation_end=False)
    put(out/'result.json',result)


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
