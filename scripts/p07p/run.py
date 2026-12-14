"""P7. Causal native PPO gate and conditional draws for one real parent per W61 job."""
import os,sys,json,traceback,math
from pathlib import Path
import numpy as np
from p02x.resident import head, ROOT, POOL, read, put
from p04.native_review import check,sha
from p04 import xdr_plan
SEED=7141214
STD=np.array([.066,.055,.08,.115])
Z=[63,66,69,72]
CARDS={'short_brake':250,'hidden_hold':750}
ARMS=['fixed','G0','G1','G2']
def name(i):return f'P04-dev-P7-h-{i:03d}'

def design(i):
    check(0<=i<64,'reserved index')
    rng=np.random.default_rng([SEED,i])
    spec=xdr_plan.get(0);d=spec['domain']
    side=1 if i%3 else -1
    medium='all_patch' if i%2 else 'rigid'
    route='reverse' if (i//2)%2 else 'forward'
    card=list(CARDS)[(i//4)%2]
    stress=bool(((i%2)+((i//2)%2)+((i//4)%2)+((i//8)%2))%2)
    mu=float(rng.uniform(.39,.48)) if stress else .5
    load=float(rng.uniform(.25,.59)) if stress else 0.
    sid=7142000+i if medium=='all_patch' and stress else None
    d.update(id=name(i),parent=i,source_group=f'P7-h-{i}',case='A',tier='p7_dev',medium=medium,
         route=route,yaw_rad=float(rng.uniform(-.009,.009)),vy_m_s=float(rng.uniform(-.006,.006)),
         hard_mu=mu,soft_mu=mu,load_kg=load,load_offset_body_m=[.051,side*.053,.025] if stress else [0.,0.,0.],
         specimen=sid,material_log_multipliers=xdr_plan._material(sid).tolist() if sid else None,
         random_key=[SEED,i],material_source='fresh_TM02' if sid else 'reference_TM02',
         reserved_combination=False,batch=1,quartet=1,levels={})
    spec.update(group='P7',protocol='P04-dev-P7-h',parent=i,seed=SEED,case='A',
        route=route,medium=medium,specimen=sid,load_kg=load,load_offset_body_m=d['load_offset_body_m'],
        domain=d,arms=ARMS,cards={card:CARDS[card]},batches=[(arm,[card]) for arm in ARMS],
        planned=4,method='pd9',model_seed=7651,policy_seed=6201,reference=None,card=card,
        action='first free B0 decision with hold enabled: commit or hold for 76 ms then commit; later decisions frozen',
        autonomy='P6 fixed early landing and later transfer, PD9 for every arm. High-level intervention only.')
    spec.pop('panel_sha256',None)
    return spec

def zeros():
    return dict(gate=np.zeros(10).tolist(),move=np.zeros((4,12)).tolist(),version=0)

def feat(obs):
    z=np.minimum(obs[Z].astype(float)/80,2)
    return np.r_[1.,z,(z[0]+z[3]-z[1]-z[2])*.5,(z[0]-z[3])*.5,(z[1]-z[2])*.5,
                 np.tanh(obs[0]),np.tanh(obs[1])]

def override(w,spec,arm,policy):
    # Called in the private, single-threaded fork only. Original proposal writer,
    # authorization, B0 mapping and actual controller paths stay intact.
    from p04 import closed_policy as cp
    base=cp.decode
    rec=dict(arm=arm,seed=[SEED,207,spec['parent']],weights=policy,state='seeking',events=[])
    gen=np.random.default_rng(rec['seed'])
    gate_u=float(gen.random());noise=gen.normal(size=4)
    def decode(actor,obs):
        t=w.ctl.start_tick
        if rec['state']=='closed' or (rec['state']=='seeking' and obs[-2]<.5):
            return base(actor,obs)
        if rec['state']=='seeking':
            x=feat(obs);p=float(1/(1+np.exp(-np.dot(policy['gate'],x))))
            rec.update(t0=t,first=obs.tolist(),x=x.tolist(),prob_wait=p,gate_u=gate_u,draw_wait=gate_u<p)
            if arm=='fixed':
                rec.update(state='closed')
                return base(actor,obs)
            if arm in ('G1','G2'):
                rec.update(state='after_hold')
                raw=np.array([0.,0.,0.,np.arctanh(.04)])
                return 1,cp.action_map(1,raw),raw,[0.,1.,0.]
        wait=rec['state']=='after_hold'
        if wait:check(t-rec['t0']>=38 and obs[-2]<.5,'illegal second decision')
        used=obs.copy()
        if arm=='G1':used[Z]=np.array(rec['first'],dtype=np.float32)[Z]
        # The complete arrival observation is retained by the native log. Only
        # "used" is allowed in both the frozen anchor and conditional network.
        import torch
        with torch.no_grad():
            logits,mu=actor(torch.from_numpy(used[None,:]))
        anchor=mu[0,0].numpy().astype(float)
        f=np.r_[feat(used),float(wait),float(arm=='G1')]
        shift=np.asarray(policy['move'])@f
        sample=shift+noise
        raw=anchor+STD*sample
        logp=float(-.5*np.sum(noise**2)-.5*len(noise)*math.log(2*math.pi))
        action=cp.action_map(0,raw)
        check(np.isfinite(action).all(),'draw')
        rec.update(state='closed',tick=t,xcond=f.tolist(),received=obs.tolist(),used=used.tolist(),
          anchor=anchor.tolist(),shift=shift.tolist(),latent=sample.tolist(),logp=logp,raw=raw.tolist(),
          proposal=action.tolist(),missing_vertical=arm=='G1')
        return 0,action,raw,[1.,0.,0.]
    cp.decode=decode
    w.closed_policy.meta.update(inference='P7 logged gate and proposal, frozen 6201 elsewhere',
        observation='policy.json stores received 217-vector; hierarchy.json stores exactly used vector and sampled likelihood',
        trained_in_current_task=False)
    return rec

def configure(w,spec,card,arm,tr,a,b):
    from p06j import control
    from p06j.impact import landing
    control.ARMS[arm]=('pd9','clean',True)
    control.configure(w,spec,card,arm,tr,a,b)
    w.ctl.impact_mode=(True,True,True);w.ctl.impact_edits=[]
    rec=override(w,spec,arm,spec['policy'])
    def evaluate(world,config,doc,raw,trace,omega,ctrl,soft,hard):
        from w62.motion.world import save
        save(w.out/'hierarchy.json',rec)
        row=landing.evaluate(w,config,doc,raw,trace,omega,ctrl,soft,hard)
        commits=read(w.out/'consumption.json')['commits']
        row['p7']=dict(hierarchy=sha(w.out/'hierarchy.json'),state=rec['state'])
        if 'proposal' in rec:
            e=next(x for x in commits if x['issued']==rec['tick'])
            check(e['action']==rec['proposal'] and e['mode']==0,'proposal not committed')
            row['p7'].update(commit=e['issued'],lift=e['lift'],targets=e['target_ids'])
        return row
    return evaluate

def compact(path,doc):
    h=read(path/'hierarchy.json')
    r=dict(success=bool(doc['success']),stop=doc['stop'],steps=doc['steps'],h=h,port=doc['port_verified'],
           full=doc['completed'],hard=doc['hard_verified'],peak=doc.get('peak_force_N'),work=doc.get('work_J'),
           slip=doc.get('slip_m'),m=doc.get('directed_progress_m'),n=doc['b0_swing_count'],event=doc['p7'],
           fourth=doc['clock_audit']['fourth'],brakes=doc['impact']['verified'],file_sha=sha(path/'result.json'))
    with np.load(path/'signals.npz')as z:
        y=z['raw_fz'][10*(doc['window'][1]-doc['window'][0]):].astype(float)
        if len(y)>=100:
            cum=np.cumsum(np.vstack((np.zeros(4),y)),0)
            r['postpeak']=float(y.max())
            r['j20']=float((cum[100:]-cum[:-100]).max()*.0002)
    # Four seconds after release. No reward for a censored low-cost prefix.
    r['score']=(-2. if not r['success'] else 1.+r['m']-.002*r['work']-2*r['slip']-.08*r['j20']-.0004*r['postpeak'])
    return r

def compare(folder,card,items,left,right,t):
    a=folder/(card+'-'+left);b=folder/(card+'-'+right)
    offset=read(a/'result.json')['window'][0];cut=t-offset
    check(cut>=0,'negative prefix')
    result=dict(cut=cut)
    with np.load(a/'signals.npz') as u,np.load(b/'signals.npz') as v:
        for k in ('applied_ctrl','raw_fz','external','material_soft','omega'):
            mult=10 if k in ('raw_fz','material_soft') else 1
            n=min(len(u[k]),len(v[k]))
            dif=np.flatnonzero((u[k][:n]!=v[k][:n]).any(1))
            result[k]=int(dif[0]) if len(dif) else None
            check(n>=cut*mult and (not len(dif) or dif[0]>=cut*mult),'premature divergence '+k)
    return result

def main(i,ck):
    from p04 import xdr_world as x
    x.load_modules();x.torch.set_num_threads(1)
    from p06j.impact.landing import Landing
    from p06j.strict import REJECT
    from p04.closed_audit import native
    rev=head();job=name(i);out=ROOT/'work/p04'/job
    check(os.environ.get('W61_SLOTS') and os.environ.get('CODEX_HOOK')=='0' and
          ROOT.name=='MCP-RL-p04-'+rev[:12] and (out.parent/(job+'.issued')).read_text().strip()==rev,'identity')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    out.mkdir(exist_ok=False)
    cfg=design(i);items={};pairs={}
    try:
        cfg.update(policy=zeros() if ck=='init' else read(Path(ck))['weights'],checkpoint=ck,
                   weights_sha=None if ck=='init' else sha(Path(ck)))
        put(out/'assignment.json',cfg)
        def verify(status,folder,arm,card,row):
            path=folder/(card+'-'+arm)
            if row.get('stop') and row['stop'] not in (x.KNOWN|{REJECT}):return 'unknown_stop'
            if row.get('hold_violation') or row.get('unbound_lift_ticks'):return 'permission_failure'
            if row['completed'] and not (row['hard_verified'] and row['port_verified']):return 'command_failure'
            items[arm]=compact(path,row)
            put(out/'panel.json',items)
        doc=x.p.execute(cfg,out,control=Landing,setup=x.dr.build,select=x.select,configure=configure,verify=verify)
        doc['blocked']=not (doc['status']=='complete' or (doc['status'] in ('no_decision','no_source') and
            doc.get('reason') in x.KNOWN|{'no registered entry'}))
        if doc['status']=='complete':
            check(len(items)==4,'incomplete panel')
            if all('t0'in r['h']for r in items.values()):
                t0=items['G0']['h']['t0']
                check(all(r['h']['t0']==t0 and r['h']['first']==items['G0']['h']['first']for r in items.values()),'first decision differs')
                for arm in ('fixed','G1','G2'):pairs[arm]=compare(out,cfg['card'],items,'G0',arm,t0)
                e=items['G1']['h'];f=items['G2']['h']
                if 'tick'in e and 'tick'in f:
                    check(e['tick']==f['tick'] and e['received']==f['received'],'post-hold fork')
                    pairs['contact']=compare(out,cfg['card'],items,'G1','G2',e['tick'])
                    check(all(e['used'][j]==(e['first'][j] if j in Z else e['received'][j]) for j in range(217)),'mask scope')
                    check(e['latent'] is not None and f['used']==f['received'],'G2 receipt')
            doc.update(eligible=len(pairs)==4,paired=pairs)
        doc=json.loads(json.dumps(doc,default=native,allow_nan=False))
    except Exception:
        error=traceback.format_exc();print(error,flush=True)
        doc=dict(status='technical_error',blocked=True,error=error)
    doc.update(id=job,source=rev,cpu=sorted(os.sched_getaffinity(0)),gpu=0,completed_panels=len(items))
    put(out/'result.json',doc)
    print(job,doc['status'],doc['blocked'],len(items),flush=True)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
