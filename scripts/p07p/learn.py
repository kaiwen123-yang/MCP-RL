"""Paired old-policy gate and conditional updates. One independent W61 receipt per group of eight.
No hypothetical forcings are single-action on-policy samples. G1 assists missing-channel calibration.
"""
import json,sys,os,traceback,hashlib
from pathlib import Path
from p02x.resident import read,put,POOL,ROOT,head
import numpy as np
import torch
from p07p.run import name,zeros,STD,Z,SEED
from p04.native_review import check,sha
BATCH=8
KLMAX=.012
EPS=.15
PILOT='8a1d227f0e49ef46e8005b9bd47203f3499f847a'
KEYS=['G0','G1','G2']
def tensor(z):return torch.as_tensor(z,dtype=torch.float64)
def fit(x,t,reg=.3):
    return np.linalg.solve(x.T@x+reg*np.eye(x.shape[1]),x.T@t)
def validate(i,policy,records):
    t=read(POOL/'jobs'/(name(i)+'.json'));base=Path(t['runtime'])
    folder=base/'work/p04'/name(i);f=folder/'result.json';doc=read(f)
    check(t['state']=='ended' and not t['exit_code'] and doc['source']==(PILOT if i==0 else head())
          and doc['id']==name(i) and not doc['blocked'],'parent identity')
    cfg=read(folder/'assignment.json')
    check(cfg['policy']==policy,'policy drift')
    entry=dict(parent=i,status=doc['status'],sha=sha(f),stage=policy['version'],route=cfg['route'],
       medium=cfg['medium'],card=cfg['card'],planned=4,executed=doc['completed_panels'])
    records.append(entry)
    if doc['status']!='complete':entry['reason']=doc.get('reason');return
    panel=read(folder/'panel.json')
    check(set(panel)==set(KEYS+['fixed']),'denominator')
    for arm,item in panel.items():
        source=folder/(cfg['card']+'-'+arm)
        check(sha(source/'result.json')==item['file_sha'] and
              sha(source/'hierarchy.json')==item['event']['hierarchy'] and read(source/'hierarchy.json')==item['h'],'parent evidence')
    entry.update(success={k:v['success'] for k,v in panel.items()},raw={k:v['score']for k,v in panel.items()})
    if not doc.get('eligible'):
        entry.update(reason='no matched decision window')
        return
    cells=[panel[k]for k in KEYS];hist=[v['h'] for v in cells]
    x=np.array(hist[0]['x']);cond=np.array([h['xcond']for h in hist])
    pr=float(1/(1+np.exp(-x@np.asarray(policy['gate']))))
    oldmu=cond@np.array(policy['move']).T
    action=np.array([h['latent']for h in hist])
    gen=np.random.default_rng([SEED,207,i]);gate_draw=gen.random()<pr
    epsilon=gen.normal(size=4)
    check(all(abs(h['prob_wait']-pr)<1e-10 and h['draw_wait']==gate_draw for h in hist)
          and np.allclose(action-oldmu,epsilon,rtol=0,atol=1.e-10),'frozen random draw')
    for m,h in enumerate(hist):
        check(np.allclose(np.array(h['anchor'])+STD*action[m],h['raw'],atol=1.e-10,rtol=0),'conditional raw')
        check(abs(-.5*np.sum(epsilon**2)-2*np.log(2*np.pi)-h['logp'])<1.e-10,'old density')
    check(hist[1]['tick']==hist[2]['tick'] and np.array_equal(hist[1]['received'],hist[2]['received']),'wait pairing')
    a,b=doc['rows'][cfg['card']+'-G0']['window'];k=hist[0]['t0']
    check(k>=b and k<=hist[1]['tick']<b+2000,'legal decision')
    # Physical time discount to the single 4 s terminal score. Failures keep the same horizon.
    dt=(b+2000-k)*.002
    terminal=np.array([v['score']for v in cells])
    q=terminal*.99**(dt/.5)
    qcond=terminal*np.array([.99**((b+2000-h['tick'])*.002/.5) for h in hist])
    entry.update(wait_prob=pr,actual_sample_under_clean_gate=KEYS[2 if gate_draw else 0],
        dt=dt,values=q.tolist(),background=float(q[1]-q[0]),information=float(q[2]-q[1]),total=float(q[2]-q[0]),
        contact_effect=doc['paired']['contact'],observed_effect=bool(doc['paired']['contact']['applied_ctrl'] is not None
            and doc['paired']['contact']['raw_fz'] is not None),z_delta_N=float(np.max(abs(
                np.array(hist[2]['used'])[Z]-np.array(hist[1]['used'])[Z]))),
        approved_swing=[v['event'].get('lift') for v in cells])
    return x,cond,pr,action,q,qcond

def train(dataset,weights,evaluation):
    xx,cc,pp,aa,qq,rr=map(np.asarray,zip(*dataset))
    n=len(xx)
    target=np.stack([qq[:,1]-qq[:,0],qq[:,2]-qq[:,1],qq[:,2]-qq[:,0]],1)
    # Distinguish B + qI from a direct G2-G0 regression. At q=1 identical fits
    # are algebraically equivalent, hence that is a null comparison.
    effects=fit(xx,target)
    oldfx=np.asarray(weights.get('effects',np.zeros_like(effects)))
    calib={}
    for q in (0.,.5,1.):
        truth=target[:,0]+q*target[:,1]
        prev=xx@oldfx
        calib[str(q)]=dict(split_rmse=float(np.mean((prev[:,0]+q*prev[:,1]-truth)**2)**.5),
            direct_clean_rmse=float(np.mean((prev[:,2]-truth)**2)**.5),expected_gap=float(truth.mean()))
    check(np.allclose(effects[:,0]+effects[:,1],effects[:,2],atol=1e-9),'decomposition')
    # Leave entire parent out of each realized conditional baseline.
    values=np.zeros_like(qq)
    for j in range(n):
        others=np.arange(n)!=j
        for mode in range(3):
            values[j,mode]=cc[j,mode]@fit(cc[others,mode],rr[others,mode])
    x,c,p,actions,ret,condret,val=map(tensor,(xx,cc,pp,aa,qq,rr,values))
    oldgate=tensor(weights['gate']);oldw=tensor(weights['move'])
    gate=oldgate.clone().requires_grad_();move=oldw.clone().requires_grad_()
    mask=torch.stack([1-p,p],dim=1)
    q=ret[:,[0,2]]
    adv=q-(q*mask).sum(1,keepdim=True)
    # Generic conditional action learns from clean-path old-policy probabilities.
    # Missing-channel examples train only their explicit indicator column.
    ca=condret-val
    oldmean=c@oldw.T
    def clipped(r,a):
        return torch.minimum(r*a,r.clamp(1-EPS,1+EPS)*a)
    def objective():
        pw=(x@gate).sigmoid()
        probs=torch.stack((1-pw,pw),1)
        ratio=probs/mask
        gate_obj=(mask*clipped(ratio,adv)).sum(1).mean()
        means=c@move.T
        logratio=.5*((actions-oldmean).square()-(actions-means).square()).sum(-1)
        choice_obj=(mask*clipped(logratio[:,[0,2]].exp(),ca[:,[0,2]])).sum(1).mean()
        # Only the missing input column is updated by the auxiliary G1 arm.
        aux_mean=(c[:,1,:-1]@move[:,:-1].detach().T)+move[:,-1]
        aux_log=.5*((actions[:,1]-oldmean[:,1]).square()-(actions[:,1]-aux_mean).square()).sum(1)
        aux=clipped(aux_log.exp(),ca[:,1]).mean()
        gkl=(mask*(mask.log()-probs.log())).sum(1)
        ckl=.5*(means-oldmean).square().sum(-1)
        clean=gkl+(mask*ckl[:,[0,2]]).sum(1)
        missing=gkl+(mask*ckl[:,[0,1]]).sum(1)
        return gate_obj,choice_obj,aux,clean,missing
    opt=torch.optim.Adam([gate,move],lr=.008)
    log=[]
    if not evaluation:
        for step in range(8):
            snap=gate.detach().clone(),move.detach().clone()
            go,co,aux,*_=objective()
            opt.zero_grad();(-(go+co+.2*aux)).backward()
            torch.nn.utils.clip_grad_norm_([gate,move],1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                go,co,aux,clean,miss=objective()
                joint=float(torch.maximum(clean,miss).max())
                check(np.isfinite(joint),'nonfinite KL')
                accept=joint<=KLMAX
                log.append(dict(step=step+1,gate=go.item(),move=co.item(),missing=aux.item(),
                    max_joint_KL=joint,mean_clean_KL=clean.mean().item(),accepted=accept))
                if not accept:
                    gate.copy_(snap[0]);move.copy_(snap[1]);break
    v=weights if evaluation else dict(version=weights['version']+1,gate=gate.detach().tolist(),
        move=move.detach().tolist(),effects=effects.tolist(),
        conditional_value=[fit(cc[:,q],rr[:,q]).tolist()for q in range(3)])
    return dict(weights=v,history=log,n=n,gate_adv=adv.tolist(),conditional_loo=values.tolist(),
        mean_effect=target.mean(0).tolist(),median_effect=np.median(target,0).tolist(),
        clean_value=float((q*mask).sum(1).mean()),initial_calibration=calib,heldout=evaluation,
        accepted_steps=sum(int(i['accepted'])for i in log),clip=EPS,kl_limit=KLMAX)

def main(batch):
    job=f'P04-dev-P7-update-{batch:02d}'
    rev=head();out=ROOT/'work/p04'/job
    check(os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0' and ROOT.name=='MCP-RL-p04-'+rev[:12]
        and (out.parent/(job+'.issued')).read_text().strip()==rev and 0<=batch<=5,'frozen learning')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});torch.set_num_threads(1)
    out.mkdir(exist_ok=False)
    records=[];d=dict(id=job,source=rev,inputs=records,batch=batch)
    try:
        old=zeros() if not batch else read(out.parent/f'P04-dev-P7-update-{batch-1:02d}'/'result.json')['weights']
        samples=[validate(i,old,records)for i in range(8*batch,8*batch+8)]
        usable=[s for s in samples if s is not None]
        check(len(usable)>=2,'fewer than two matched old-policy parents')
        d.update(train(usable,old,batch>=4),blocked=False,status='evaluation' if batch>=4 else 'learned',
           control='fixed early, PD9',scope='one eligible decision per parent, conditional on a complete paired panel')
        if batch<4:check(d['accepted_steps']>0,'no KL-feasible parameter update')
    except Exception:
        d.update(blocked=True,error=traceback.format_exc(),status='technical_error')
        print(d['error'])
    put(out/'result.json',d)
    print(job,d['status'],d.get('n'),d.get('accepted_steps'),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
