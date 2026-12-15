"""P08. Native timing trials or mixed-load throughput replications. One COW parent."""
import os,sys,traceback,json,hashlib
import numpy as np
from p02x.resident import ROOT,head,put,read
from p07p.external_plan import chk,sha,digest,CARD,RESULT,prior,ARMS as ORIGINAL
from p07p.run import feat,Z,STD,compact,compare
from p04 import xdr_plan

SEED=8151215
BENCH={k:ORIGINAL[k] for k in ('fixed','i1','w0','w1')}
# 52 and 76 ms inside the B0 [50,100] ms contract. Same head, no action noise.
TIMING=dict(fixed=None,instant=(0,1,0,0,0),early=(1,1,0,0,0),
            fresh=(1,1,0,0,0),oldz=(1,1,1,0,0),flag=(1,1,0,1,0),both=(1,1,1,1,0))
ARMS=TIMING

def factors(i):
    start=900 if 900<=i<948 else 800
    chk(start<=i<(948 if start==900 else 836),'P08 parent')
    b,s=divmod(i-start,16)
    soft,rev,load,wire=[int((s>>k)&1) for k in range(4)]
    if start==800 and b==2:load,wire=rev,soft^rev
    return dict(block=b,soft=soft,reverse=rev,offset=load,wire=wire,
        low_mu=(soft+rev+load+wire+b)%2,side=1 if (soft+rev+wire+b//2)%2==0 else -1)
def key(i):return f'P04-dev-P8-domain-{i:03d}'

def design(i,weights):
    d=factors(i);cfg=xdr_plan.get(0);dom=cfg['domain']
    rng=np.random.default_rng([SEED,i]);sid=8159000+i if d['soft'] else None
    mu=float(rng.uniform(.36,.425)) if d['low_mu'] else .5
    load=float(rng.uniform(.40,.78))if d['offset'] else 0.
    dom.update(id=key(i),parent=i,source_group=f'P8-{i}',case='A',tier='p8_development',
        route='reverse' if d['reverse'] else 'forward',medium='all_patch' if d['soft'] else 'rigid',
        yaw_rad=float(rng.uniform(-.015,.015)),vy_m_s=float(rng.uniform(-.010,.010)),
        hard_mu=mu,soft_mu=mu,load_kg=load,
        load_offset_body_m=[.055,d['side']*.072,.022] if load else [0.,0.,0.],
        specimen=sid,material_log_multipliers=xdr_plan._material(sid).tolist() if sid else None,
        random_key=[SEED,i],material_source='fresh_TM02' if sid else 'reference_TM02',
        reserved_combination=True,batch=d['block']+1,quartet=1,levels=d)
    cfg.update(group='P8',protocol='P04-dev-P8-x',parent=i,seed=SEED,case='A',route=dom['route'],
        medium=dom['medium'],specimen=sid,load_kg=load,load_offset_body_m=dom['load_offset_body_m'],
        domain=dom,arms=list(ARMS),cards=CARD,batches=[(a,list(CARD))for a in ARMS],planned=len(CARD)*len(ARMS),
        method='pd9',model_seed=7651,policy_seed=6201,reference=None,profile='wire' if d['wire']else 'clean',
        policy=weights,action='first admissible B0 commit; 52 or 76 ms hold; no new geometry authority',
        autonomy='native PD9, common early fixed braking and later transfer; frozen after intervention')
    cfg.pop('panel_sha256',None)
    return cfg

def apply_policy(w,spec,arm):
    from p04 import closed_policy as cp
    import torch
    old=cp.decode;weights=spec['policy'];op=ARMS[arm]
    rng=np.random.default_rng([SEED,307,spec['parent']]);uniform=float(rng.random());eps=rng.normal(size=4)
    data=dict(arm=arm,op=op,state='seeking',gate_u=uniform,weights=digest(weights),epsilon=eps.tolist())
    def act(actor,obs):
        tick=w.ctl.start_tick
        if data['state']=='closed' or (data['state']=='seeking' and obs[-2]<.5):return old(actor,obs)
        if data['state']=='seeking':
            x=feat(obs);p=float(1/(1+np.exp(-np.dot(weights['gate'],x))))
            data.update(first=obs.tolist(),t0=tick,prob_wait=p,x=x.tolist(),
                learned_wait=uniform<p,prior_wait=uniform<.5,greedy_wait=p>.5)
            if op is None:
                data['state']='closed'
                return old(actor,obs)
            if op[0]:
                data['state']='holding'
                ms=52 if arm=='early' else 76
                data.update(request_ms=ms)
                raw=np.array([0.,0.,0.,np.arctanh((ms-75.)/25.)])
                chk(abs(cp.action_map(1,raw)[3]*1000-ms)<1e-8,'hold scale')
                return 1,cp.action_map(1,raw),raw,[0.,1.,0.]
        wait,learnt,stale,bit,stochastic=op
        if wait:
            data['actual_ms']=2*(tick-data['t0'])
            chk(obs[-2]<.5 and data['actual_ms']>=data['request_ms'],'hold maturity')
        used=obs.copy()
        if stale:used[Z]=np.asarray(data['first'],dtype=np.float32)[Z]
        with torch.no_grad():_,mu=actor(torch.from_numpy(used[None,:]))
        anchor=mu[0,0].numpy().astype(float)
        f=np.r_[feat(used),float(wait),float(bit)]
        shift=(np.asarray(weights['move'])@f)*learnt
        raw=anchor+STD*(shift+eps*stochastic)
        command=cp.action_map(0,raw);chk(np.isfinite(command).all(),'nonfinite B0')
        data.update(tick=tick,received=obs.tolist(),used=used.tolist(),shift=shift.tolist(),
            conditional=f.tolist(),anchor=anchor.tolist(),raw=raw.tolist(),proposal=command.tolist(),state='closed')
        return 0,command,raw,[1.,0.,0.]
    cp.decode=act
    w.closed_policy.meta.update(inference='P8 logged first commitment, all later proposals native 6201',
        observation='policy.json records arrival; hierarchy.json records transformed conditional input and selected arm',
        trained_in_current_task=False)
    return data

def configure(w,spec,card,arm,tr,a,b):
    from p06j import control
    from p06j.impact import landing
    control.ARMS[arm]=('pd9',spec['profile'],True)
    control.configure(w,spec,card,arm,tr,a,b)
    w.ctl.impact_mode=(True,True,True);w.ctl.impact_edits=[]
    h=apply_policy(w,spec,arm)
    def evaluate(world,config,doc,raw,trace,omega,ctrl,soft,hard):
        from w62.motion.world import save
        save(w.out/'hierarchy.json',h)
        result=landing.evaluate(world,config,doc,raw,trace,omega,ctrl,soft,hard)
        row=dict(hierarchy=sha(w.out/'hierarchy.json'),state=h['state'])
        if 'proposal'in h:
            event=next(e for e in read(w.out/'consumption.json')['commits'] if e['issued']==h['tick'])
            chk(event['mode']==0 and event['action']==h['proposal'],'conditional commitment')
            row.update(commit=event['issued'],lift=event['lift'],targets=event['target_ids'])
        result.update(p7=row)
        return result
    return evaluate

def signals(path):
    h=hashlib.sha256()
    with np.load(path/'signals.npz') as z:
        for k in sorted(z.files):
            a=z[k]
            h.update(repr((k,a.shape,str(a.dtype))).encode())
            h.update(a.tobytes())
    return h.hexdigest()

def run(job,i):
    global ARMS
    ARMS=TIMING if i>=900 else BENCH
    stamp=sha(RESULT)
    waitref='fresh' if i>=900 else 'w0'
    positions=len(CARD)*len(ARMS)
    from p04 import xdr_world as x
    x.load_modules();x.torch.set_num_threads(1)
    from p06j.impact.landing import Landing
    from p06j.strict import REJECT
    from p04.closed_audit import native
    rev=head();out=ROOT/'work/p04'/job
    chk(os.environ.get('W61_SLOTS') and os.environ.get('CODEX_HOOK')=='0' and
      ROOT.name=='MCP-RL-p04-'+rev[:12] and (out.parent/(job+'.issued')).read_text().strip()==rev,'frozen lease')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    out.mkdir(exist_ok=False)
    tables={c:{}for c in CARD};pairs={};alias={};outcome={}
    try:
        training=prior()
        chk(training and stamp==training['checkpoint'] and sha(RESULT)==stamp,'upstream provenance')
        weights=read(RESULT)['weights'];chk(digest(weights)==training['weights'],'weight load')
        cfg=design(i,weights);cfg.update(training=training,job=job)
        put(out/'assignment.json',cfg)
        # Remove duplicate frozen interventions only if they provably have identical
        # controller inputs and do not change any persistent state. Retain all planned labels.
        def share(card,new,prior_arm):
            if new in tables[card]:return
            for label,cards in cfg['batches']:
                if label==new and card in cards:
                    cards.remove(card)
                    tables[card][new]=tables[card][prior_arm]
                    alias[card+'-'+new]=card+'-'+prior_arm
                    return
        def verify(status,folder,arm,card,row):
            if row.get('stop') and row['stop'] not in x.KNOWN|{REJECT}:return 'unknown_stop'
            if row.get('unbound_lift_ticks') or row.get('hold_violation'):return 'commitment_failure'
            if row['completed'] and not (row['hard_verified'] and row['port_verified']):return 'command_failure'
            tab=tables[card];path=folder/(card+'-'+arm);obs=compact(path,row);h=obs['h']
            tab[arm]=obs;obs['signals']=signals(path)
            if arm=='fixed' and 't0'not in h:
                for other in list(ARMS)[1:]:share(card,other,arm)
            elif arm!='fixed':
                ref=tab['fixed']['h']
                chk('t0' in ref and h['first']==ref['first'] and h['t0']==ref['t0'] and h['gate_u']==ref['gate_u'],'first decision prefix')
                pair='fixed'
                if ARMS[arm][0] and arm not in (waitref,'early'):
                    pair=waitref
                    a=tab[pair]['h']
                    chk(('tick'in h)==('tick'in a),'different wait permission')
                    if 'tick'in h:chk(a['tick']==h['tick'] and a['received']==h['received'],'hold prefix')
                cut=h['tick'] if pair==waitref and 'tick'in h else h['t0']
                pairs[card+'-'+arm]=dict(reference=pair,**compare(folder,card,tab,pair,arm,cut))
                if 'tick'in h:
                    expected=np.asarray(h['received']).copy()
                    if ARMS[arm][2]:expected[Z]=np.asarray(h['first'])[Z]
                    chk(h['used']==expected.tolist() and h['conditional'][-1]==ARMS[arm][3],'masked channel')
            if card=='hidden_hold' and ('short_brake-'+arm) in status['rows']:
                common=x.same_estimator(folder,arm)
                status['checks'][arm]=common
                if common['matched'] is False:return 'pre-release divergence'
            put(out/'panel.json',dict(arms=tables,pairs=pairs,aliases=alias))
        doc=x.p.execute(cfg,out,control=Landing,setup=x.dr.build,select=x.select,configure=configure,verify=verify)
        doc['blocked']=not (doc['status']=='complete' or (doc['status'] in ('no_decision','no_source')
                              and doc.get('reason') in x.KNOWN|{'no registered entry'}))
        if doc['status']=='complete':
            chk(len(doc['rows'])+len(alias)==positions and all(set(tables[c])==set(ARMS)for c in CARD),'positions')
            for card,table in tables.items():
                outcome[card]={k:dict(score=u['score'],success=u['success'],signal=u['signals'],
                    request=u['h'].get('request_ms'),actual=u['h'].get('actual_ms'),
                    t0=u['h'].get('t0'),commit=u['h'].get('tick')) for k,u in table.items()}
        doc.update(aliases=alias,weights_sha=training['weights'],checkpoint=stamp,policy_estimates=outcome,
          unissued=positions-len(doc['rows'])-len(alias),panel=sha(out/'panel.json') if (out/'panel.json').exists()else None)
        doc=json.loads(json.dumps(doc,default=native,allow_nan=False))
    except Exception:
        err=traceback.format_exc();print(err,flush=True)
        doc=dict(status='technical_error',blocked=True,error=err)
    doc.update(id=job,source=rev,physical=sum(len(t)for t in tables.values())-len(alias),positions=positions,gpu=0,
               cpu=sorted(os.sched_getaffinity(0)))
    doc.update(signature=digest([doc['status'],doc.get('reason'),outcome,doc.get('branch_steps')]))
    put(out/'result.json',doc)
    print(job,doc['status'],doc['physical'],doc['blocked'],flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
