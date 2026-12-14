"""S7 holdout study. Read sealed telemetry, train offline, never issue a command."""
from p07.common import *
from p07.force_net import ARMS, Forecast, TICKS, RISK_N, objective, forecast
from p07 import force_net
from p06 import timed
from collections import defaultdict
from itertools import combinations
import math
import time
import numpy as np
import torch
from torch.nn import functional as F

STEPS, BATCH, PAIRS = 2048, 256, 32
AGE = {
    7661:'16ebd7a62fe81a0d3fe0667db05e0de769f1e50f582931434da2fd9687e92dc9',
    7662:'4663c7fdc9bd7deee9867491f181533277ea175ee71ea30d691e7f85fe9dcd04',
    7663:'578e1f06cb58089ca9d22b463848fa1f5e3794fb0143c99e8672e033b37e4e4a',
}
SPLITS = ('train','val','test')
INPUTS = ('x','pd','role','action','offset')


def code():
    return dict(encoder=sha(LF/'large_model.py'), timing=sha(timed.__file__),
                decoder=sha(force_net.__file__), fit=sha(__file__))


def digest(model):
    h = hashlib.sha256()
    for x in model.state_dict().values():
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def source(net, seed):
    task = f'P04-dev-S6-fusion-age-{seed}'
    path, r = complete(task)
    f = path/'weights.pt'
    check(r['roundtrip'] and r['checkpoint']==r['files']['weights.pt']==AGE[seed]==sha(f),
          'unverified P06 age model')
    s = torch.load(f, weights_only=True, map_location='cpu')
    c = s['config']
    check(json.loads(json.dumps(c,allow_nan=False))==r['config'] and c['arm']=='age' and c['seed']==seed and
          s['step']==r['steps']==2048 and c['parameters']==72729567, 'age configuration')
    check(c['timed_sha']==sha(timed.__file__) and
          sha(LF/'large_model.py')=='5c65f7f81f5d99f2e76c31bf11c469aca9d7a04a382b0b1505de10fcfdd4cc91',
          'base architecture changed')
    net.history.load_state_dict(s['model'], strict=True)
    return dict(task=task, source=r['source'], sha256=AGE[seed])


def data(device):
    f, r = complete(PREFIX+'corpus')
    for k in ('meta.json','corpus.npz'):
        check(sha(f/k)==r['files'][k], 'corpus digest '+k)
    m = read(f/'meta.json')
    check(m['version']=='J6-events-v1' and abs(RISK_N-180.)<1e-8, 'dataset version')
    with np.load(f/'corpus.npz',allow_pickle=False) as z:
        a = {k:z[k] for k in z.files if k not in ('future_force','impulse')}
    ids = [np.flatnonzero(a['split']==i) for i in range(3)]
    parents = [set(a['parent'][ix]) for ix in ids]
    check(sum(map(len,ids))==m['n'] and all(len(p) for p in parents) and
          all(not (left & right) for left,right in combinations(parents,2)) and
          not a['dev_anchor'][a['split']>0].any(), 'parent isolation')
    check(a['action'].shape==(m['n'],len(m['action'])) and
          np.all(a['role'].sum(1)==2) and np.all(a['offset_ms']+a['horizon_ms']==450),
          'public input contract')
    # P06 stamps are extra packet age in 2 ms ticks divided by 10.
    x = np.concatenate((a.pop('x'),a.pop('age')[:,:,None]/20.,a.pop('repeat')[:,:,None]),2)
    pd = a.pop('pd')[:,-1].copy()
    hit = a['status']==1
    early = a['first_risk_ms']>=0
    valid = a['valid_ticks'].astype('int64')
    horizon = (a['horizon_ms']/2).astype('int64')
    first = np.maximum(1,np.ceil(a['first_risk_ms']/2).astype('int64'))
    end = np.where(hit,np.ceil(a['time_ms']/2).astype('int64'),np.maximum(valid,first))
    check(np.all((first<=end)&(end<=horizon)&(horizon<=TICKS)&(valid>0)) and
          np.all((~(early&hit))|(a['first_risk_ms']<a['time_ms'])), 'clock order')
    # Trace cutoffs (even observed short nonconfirmations) are only supervised
    # until the observable endpoint. Never infer a 450 ms negative from them.
    full = hit | (valid==horizon)
    ok = full & (a['pre_peak']>=0) & (a['pre_impulse']>=0)
    mark = np.stack((a['pre_peak']/180.,a['pre_impulse']/.6),1)
    d = dict(x=x,pd=pd,role=a['role'],action=a['action'],offset=a['offset_ms'],
             valid=valid,horizon=horizon,confirmed=hit,end=end,early=early,first=first,
             full=full,mark_ok=ok,marks=mark,run=a.pop('load_run'),curve=a.pop('pre_force_curve'))
    check(all(np.isfinite(b).all() for b in d.values()), 'finite data')
    arrays = {k:torch.as_tensor(v,device=device) for k,v in d.items()}
    pairs = []
    for ix in ids:
        groups = defaultdict(list)
        for j in ix[ok[ix]]:
            groups[a['group'][j]].append(j)
        matches = []
        for group, members in groups.items():
            for i,j in combinations(members,2):
                if np.array_equal(a['action'][i],a['action'][j]):
                    continue
                check(a['parent'][i]==a['parent'][j] and a['tick'][i]==a['tick'][j] and
                      all(np.array_equal(d[k][i],d[k][j]) for k in ('x','pd','role','offset')),
                      'prefix equality')
                matches.append((i,j))
        pairs.append(np.array(matches,dtype='int64').reshape(-1,2))
    return arrays,a,ids,pairs,dict(dataset=r['files']['corpus.npz'],metadata=r['files']['meta.json'],
          source=r['source'],actions=m['action'],splits=m['splits'],matches=list(map(len,pairs)))


def sample_grid(ids, pairs, seed):
    rng = np.random.default_rng(14700+seed)
    n = PAIRS if len(pairs) else 0
    base = rng.choice(ids,size=(STEPS,BATCH-2*n))
    if n:
        pairs = pairs[rng.integers(len(pairs),size=(STEPS,n))].reshape(STEPS,2*n)
        base = np.concatenate((pairs,base),1)
    return base,n


def pair_loss(y, z, n):
    # Supervise observed within-prefix differences in pre-takeover burden.
    # An arm without plan features cannot explain a nonzero conditional effect.
    if n==0:
        return y['hit'].new_zeros(())
    weights = y['logw'][:2*n].exp()
    marks = (weights[:,:,None]*y['levels'][:2*n,:,:,1]).sum(1)
    e = (marks-z['marks'][:2*n]).view(n,2,2)
    return F.smooth_l1_loss(e[:,0],e[:,1],beta=.10)


PRIOR_FIT="4880275035e24f9197a1b3b202854f7b0eeff5769ad3875ec05420225e64d7f9"
PRIOR_REV="723255b09c9888aefd408732c24c20fb6e5fee98"

def save_predictions(path,v,a):
    # Avoid the overloaded time_ms key. Predicted and ground-truth times are different fields.
    arrays={k:x for k,x in v.items() if k!='time_ms'}
    arrays['predicted_time_ms']=v['time_ms']
    arrays['observed_time_ms']=a['time_ms']
    for k in ('trial','group','parent','split','swing','tick','offset_ms','horizon_ms',
              'status','follow_ms','pre_peak','pre_impulse','first_risk_ms'):
        check(k not in arrays,'archive field collision '+k)
        arrays[k]=a[k]
    np.savez_compressed(path,**arrays)
    with np.load(path,allow_pickle=False)as z:
        check(set(z.files)==set(arrays)and all(np.array_equal(z[k],a0)for k,a0 in arrays.items()),'prediction readback')

def load(path, device='cpu'):
    saved = torch.load(path,map_location='cpu',weights_only=True)
    cfg = saved['config']
    legacy=cfg['source']==PRIOR_REV and cfg['seed']==7661 and cfg['code']==dict(code(),fit=PRIOR_FIT)
    check(saved['step']==cfg['steps']==STEPS and (cfg['code']==code() or legacy),'checkpoint binding')
    net = Forecast(cfg['arm'], len(cfg['corpus']['actions']))
    net.load_state_dict(saved['model'],strict=True)
    return net.to(device).eval(),cfg


def inputs(d, ix):
    return tuple(d[k].index_select(0,ix) for k in INPUTS)


@torch.inference_mode()
def predict(net, d):
    # Full precision evaluation at the sealed endpoint. No adaptive selection.
    net.eval()
    store = defaultdict(list)
    for i in range(0,len(d['x']),BATCH):
        ix = torch.arange(i,min(i+BATCH,len(d['x'])),device=d['x'].device)
        y = net(*inputs(d,ix))
        res = forecast(y,d['horizon'][ix])
        for k,v in res.items():
            if k=='force':
                mask = torch.arange(TICKS,device=v.device)[None,:]<d['valid'][ix,None]
                v = ((v-d['curve'][ix]).abs().mean(-1)*mask).sum(-1)/mask.sum(-1).clamp_min(1)
            store[k].append(v.cpu().numpy())
    out = {k:np.concatenate(v)for k,v in store.items()}
    out['curve_mae_N'] = out.pop('force')
    out['peak_hat_N'] = 180.*out['levels'][:,0,1]
    out['impulse_hat_Ns'] = .6*out['levels'][:,1,1]
    check(all(np.isfinite(v).all()for v in out.values()),'non-finite evaluation')
    for k in ('risk_cdf','confirm_cdf'):
        z=out[k]
        check(z.min()>=0 and z.max()<1.0001 and (np.diff(z,axis=1)>=-1e-6).all(), 'first-hit measure')
    return out


def avg(x):
    return float(np.mean(x)) if len(x) else None


def scores(v, a, ix):
    positive = a['status'][ix]==1
    valid = positive|(a['valid_ticks'][ix]*2>=a['horizon_ms'][ix])
    risk = a['first_risk_ms'][ix]>=0
    known = valid|risk
    confirm = v['p_confirm'][ix]
    prob = v['p_risk'][ix]
    peak = valid&(a['pre_peak'][ix]>=0)
    imp = valid&(a['pre_impulse'][ix]>=0)
    timing = (v['time_ms'][ix]-a['time_ms'][ix])[positive]
    return dict(n=len(ix),n_confirmed=int(positive.sum()),full_or_confirmed=int(valid.sum()),
        censored=int((a['status'][ix]<0).sum()),observed_nonconfirmation=int((a['status'][ix]==0).sum()),
        risk_known=int(known.sum()),risk_positive=int(risk.sum()),risk_missed=int((risk&(prob<.5)).sum()),
        risk_false_alarms=int((known&~risk&(prob>=.5)).sum()),
        risk_brier=avg(((risk-prob)**2)[known]),
        redraw_brier=avg(((risk-v['p_risk_redraw'][ix])**2)[known]),
        confirmation_brier=avg(((positive-confirm)**2)[valid]),
        time_mae_ms=avg(abs(timing)),time_bias_ms=avg(timing),within10=avg(abs(timing)<=10),
        peak_mae_N=avg(abs(v['peak_hat_N'][ix]-a['pre_peak'][ix])[peak]),
        impulse_mae_Ns=avg(abs(v['impulse_hat_Ns'][ix]-a['pre_impulse'][ix])[imp]),
        curve_mae_N=avg(v['curve_mae_N'][ix]),
        timing_brier={str(h):time_brier(v,a,ix,h) for h in (80,120,160,200,240,300)})


def time_brier(v,a,ix,h):
    pos = (a['status'][ix]==1)&(a['time_ms'][ix]<=h)
    know = pos|(a['follow_ms'][ix]>=h)
    return dict(n=int(know.sum()),brier=avg(((v['confirm_cdf'][ix,h//2-1]-pos)**2)[know]))


def contrasts(v,a,pairs):
    if len(pairs)==0:
        return dict(n=0)
    i,j=pairs.T
    true=a['pre_peak'][i]-a['pre_peak'][j]
    pred=v['peak_hat_N'][i]-v['peak_hat_N'][j]
    informative=abs(true)>=1.
    pred=np.where(abs(pred)<=1e-4,0.,pred)
    reg=np.where(pred>0,np.maximum(0.,-true),np.where(pred<0,np.maximum(0.,true),abs(true)*.5))
    return dict(n=len(i),groups=len(np.unique(a['group'][i])),parents=len(np.unique(a['parent'][i])),
        mae_delta_N=avg(abs(true-pred)),mean_peak_regret_N=avg(reg),
        informative=int(informative.sum()),same_order=avg(((pred*true)>0)[informative]),
        predicted_tie=avg((abs(pred)<=1e-4)[informative]))

def train(out, rev, arm, seed):
    check(arm in ARMS and seed in AGE and torch.cuda.is_bf16_supported(),'registered BF16 worker')
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    put(out/'live.json',dict(at=now(),phase='loading',step=0))
    d,a,ids,pairs,stats=data('cuda')
    grid,n=sample_grid(ids[0],pairs[0],seed)
    torch.manual_seed(50800+seed)
    net=Forecast(arm,d['action'].shape[1])
    base=source(net,seed)
    acts=a['action'][ids[0]]
    net.centre.copy_(torch.from_numpy(acts.mean(0)))
    net.scale.copy_(torch.from_numpy(acts.std(0).clip(.15)))
    cfg=dict(arm=arm,seed=seed,at=now(),source=rev,steps=STEPS,batch=BATCH,
             examples=STEPS*BATCH,paired_rows=2*n,initial=digest(net),
             schedule=hashlib.sha256(grid.tobytes()).hexdigest(),corpus=stats,
             parent_checkpoint=base,code=code(),selection='final-only',
             parameters=sum(p.numel() for p in net.parameters()),
             trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
             adaptation='age encoder blocks 8:12 and final norm, new decoder; no controller updates',
             design='plain: neither; role: foot roles; action: declared plan; joint: both. All arms use identical ordered event likelihood.',
             inputs='65 received packets + age/20ms and repeat; PD9 latest; assigned pair if role; public plan if action; elapsed offset.',
             risk='Strict old-foot >180 N before assigned 40 ms takeover within 450 ms of lift. Diagnostic, no deployment authority.',
             closed_loop=False,simulation_only=True)
    put(out/'start.json',cfg)
    idx=torch.from_numpy(grid).cuda()
    net=net.cuda().train()
    trunk=[];head=[]
    for key,p in net.named_parameters():
        if p.requires_grad:
            (trunk if key.startswith('history.') else head).append(p)
    opt=torch.optim.AdamW([{'params':trunk},{'params':head}],betas=(.9,.98),
                          weight_decay=.01,eps=1e-8,fused=True)
    checked = (net.history.blocks[-1].qkv.weight, net.slot.weight)
    initial_probe = [w.detach().clone() for w in checked]
    logs=[]
    t0=time.monotonic()
    with (out/'progress.jsonl').open('x',encoding='utf8') as log:
        for step in range(1,STEPS+1):
            factor=min(step/96.,1.)*(.1+.45*(1.+math.cos(math.pi*step/STEPS)))
            for group,lr in zip(opt.param_groups,(7.e-6,2.e-4)):
                group['lr']=factor*lr
            z={k:v.index_select(0,idx[step-1]) for k,v in d.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                y=net(*(z[k] for k in INPUTS))
            loss,terms=objective(y,z)
            effect=pair_loss(y,z,n)
            total=loss+.40*effect
            total.backward()
            gn=torch.nn.utils.clip_grad_norm_(trunk+head,1.,foreach=True)
            opt.step()
            logs.append(torch.cat((terms,torch.stack((effect.detach(),total.detach(),gn.detach())))))
            if step in (1,4,16,32) or step%64==0 or step==STEPS:
                values=torch.stack(logs).mean(0).tolist()
                check(np.isfinite(values).all(),'non-finite loss')
                elapsed=time.monotonic()-t0
                actual=[int(opt.state[w]['step'].item()) for w in checked]
                change=[float((w.detach()-v).abs().max()) for w,v in zip(checked,initial_probe)]
                check(actual==[step,step] and min(change)>0 and np.isfinite(change).all(),
                      'require actual optimizer advances for encoder and decoder')
                row=dict(at=now(),step=step,optimizer_steps=actual[0],trunk_delta=change[0],decoder_delta=change[1],
                         phase='training',elapsed_s=elapsed,samples_s=step*BATCH/elapsed,
                         reserved=torch.cuda.max_memory_reserved()/1048576,
                         allocated=torch.cuda.max_memory_allocated()/1048576,
                         trunk_lr=opt.param_groups[0]['lr'],head_lr=opt.param_groups[1]['lr'])
                row.update(zip(('base_loss','event_nll','run_ce','force_loss','mark_loss','brier',
                                'effect_loss','loss','gradient_norm'),values))
                if step in (1,STEPS):
                    row.update(trunk_gradient=float(net.history.blocks[-1].qkv.weight.grad.norm()),
                               plan_gradient=float(net.plan[0].weight.grad.norm()),
                               role_gradient=float(net.roles[0].weight.grad.norm()))
                log.write(json.dumps(row,allow_nan=False)+'\n')
                log.flush();put(out/'live.json',row);print(row,flush=True)
                logs.clear()
    check(len(opt.state)==len(trunk+head) and all(int(st['step'].item())==STEPS for st in opt.state.values()),
          'all trainable parameters updated')
    net.eval()
    final_hash=digest(net)
    check(final_hash!=cfg['initial'],'weights unchanged')
    f=out/'weights.pt'
    temp=f.with_suffix('.partial')
    torch.save(dict(config=cfg,step=STEPS,model=net.state_dict()),temp)
    temp.replace(f)
    # Final inference on a reloaded checkpoint only. Verify exact FP32 outputs.
    probe=inputs(d,idx[0,:16])
    with torch.inference_mode():
        expected=net(*probe)
    del opt,net,head,trunk,y,z,total,loss,effect
    torch.cuda.empty_cache()
    model,cfg2=load(f,'cuda')
    check(cfg2==cfg and digest(model)==final_hash,'reload weights')
    with torch.inference_mode():
        actual=model(*probe)
        check(all(torch.equal(expected[k],actual[k])for k in expected),'FP32 roundtrip')
    put(out/'live.json',dict(at=now(),step=STEPS,phase='offline evaluation'))
    return end_metrics(out,model,d,a,ids,pairs,arm,seed,cfg,row,final_hash,STEPS)

def end_metrics(out,model,d,a,ids,pairs,arm,seed,cfg,row,final_hash,new_updates):
    f=out/'weights.pt'
    v=predict(model,d)
    save_predictions(out/'predictions.npz',v,a)
    evaluation={}
    for name,ix,p in zip(SPLITS,ids,pairs):
        parents={str(k):scores(v,a,ix[a['parent'][ix]==k])for k in sorted(set(a['parent'][ix]))}
        by_offset={str(int(k)):scores(v,a,ix[a['offset_ms'][ix]==k]) for k in (0,50,100,150)}
        evaluation[name]=dict(overall=scores(v,a,ix),by_parent=parents,by_offset=by_offset,
                              paired=contrasts(v,a,p))
    put(out/'evaluation.json',dict(at=now(),metrics=evaluation,checkpoint=sha(f),
        units='force N, impulse N s, timing ms. force curve is per-tick (2 ms) mean, not raw 5 kHz peak.',
        clock='First observed takeover bin; p_risk counts substep-ordered first exceedance before confirmation. For censored events use observed survival only.',
        marks='Weighted mixture of component quantile estimates; levels are summaries, not quantiles of the full mixture.',
        redraw='Recombine time and old-risk latent scenarios independently at evaluation, preserving timing marginal. Diagnostic, not a trained model.',
        pairing='Grouped observed history + prior command and force digests. Distinct plans, matched-prefix descriptive effects, not randomized interventions. Same-order denominator excludes absolute peak deltas <1 N.',
        status='Only confirmed or fully observed target windows count as negatives. Censored positives remain known for risk. Per-parent scores retained.',
        limitations='Reused simulated trajectories, only a controller configuration query; no fresh intervention, action authority or prospective generalization claim.'))
    summary={name:dict(**evaluation[name]['overall'],paired=evaluation[name]['paired'])for name in SPLITS}
    put(out/'live.json',dict(at=now(),step=STEPS,phase='complete',result=summary['test']))
    return dict(ok=True,arm=arm,seed=seed,steps=STEPS,new_updates=new_updates,optimizer_steps=row['optimizer_steps'],weight_digest=final_hash,roundtrip=True,source_checkpoint=AGE[seed],
                config=cfg,final=row,checkpoint=sha(f),prediction_sha=sha(out/'predictions.npz'),
                summary=summary,peak_reserved_mib=torch.cuda.max_memory_reserved()/1048576,
                closed_loop=False,simulation_steps=0)


def finalize(out,rev,arm,seed):
    # These jobs finished their optimizer and first exact GPU readback.
    # No repeat sampling, no optimizer, and no edit to any previous file.
    check(seed==7661 and arm in ARMS,'not a recovery job')
    orig=PREFIX+f'forecast-{arm}-{seed}'
    j=read(POOL/(orig+'.json'));base=BASE/('MCP-RL-p04-'+PRIOR_REV[:12])
    src=base/'work/p04'/orig
    check(j['state']=='ended' and j['exit_code']==1 and Path(j['runtime'])==base and
          j['command'][1:]==['-B','-u','-m','p07.force',arm,str(seed)] and
          sha(base/'scripts/p07/force.py')==PRIOR_FIT and read(src/'live.json')['phase']=='offline evaluation',
          'technical exception scope')
    error=read(src/'error.json')
    check('time_ms' in error['message'] and 'multiple values' in error['message'] and
          'savez_compressed' in error['traceback'] and error['source']==PRIOR_REV,'unrecognized failure')
    row=json.loads((src/'progress.jsonl').read_text().splitlines()[-1])
    check(row['optimizer_steps']==row['step']==STEPS and min(row['trunk_delta'],row['decoder_delta'])>0,'invalid updates')
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    put(out/'live.json',dict(at=now(),phase='recover predictions',step=0))
    # Hard links for immutable, otherwise ineligible evidence. No duplicate archive.
    files=['weights.pt','progress.jsonl','start.json']
    for k in files:os.link(src/k,out/k)
    d,a,ids,pairs,stats=data('cuda')
    net,cfg=load(out/'weights.pt','cuda')
    check(cfg['corpus']==stats and cfg==read(src/'start.json') and cfg['source']==PRIOR_REV
          and cfg['seed']==seed and cfg['arm']==arm and cfg['parent_checkpoint']['sha256']==AGE[seed],'binding')
    final_hash=digest(net)
    check(final_hash!=cfg['initial'] and sha(out/'weights.pt')==sha(src/'weights.pt'),'weights')
    put(out/'recovery.json',dict(original=orig,job=j,ticket_sha256=sha(POOL/(orig+'.json')),training_updates=0,
                                 evaluation_error=error,prior_end=read(src/'live.json'),weight=sha(src/'weights.pt')))
    return end_metrics(out,net,d,a,ids,pairs,arm,seed,cfg,row,final_hash,0)

if __name__=='__main__':
    arm,s=sys.argv[1:]
    run(f'final-{arm}-{s}',finalize if int(s)==7661 else train,arm,int(s))
