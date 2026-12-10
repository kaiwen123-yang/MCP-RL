"""Deduct the already issued v2 identities and select only the still-empty B1 cells."""
from w63.next.registry import ROOT,J,OUT,CFG,sha,read,write,now
from w63.next.evidence_queue import account
from w63.next.target_timing import screen
from w63.next.contact import Margin,FootChart,QUICK,WAIT,PROTECT,TRANSFER,translate,TARGET
from w63.next.contact_replay import rotation
from w63.ef_joint import target_candidate
from w62.motion.b0 import resolved_offset
from pathlib import Path
import numpy as np
R=ROOT/'scripts/w63/repair'
ADMISSION=OUT/'repair-admission.json'
def prepare():
    d=account();old=read(OUT/'r6-registration.json');wp=read(OUT/'repair-wait-screen.json')
    r2=read(OUT/'repair-wbc-admission.json');r1=read(OUT/'r1-contact.json')
    assert r2['candidate_sha256']==sha(R/'wbc.py') and r2['registered_sha256']==sha(OUT/'repair-wbc-registration.json')
    assert wp['wait_sha256']==sha(R/'wait.py')
    assert r2['timed_quick_trigger_free']==r2['timed_quick_total']==8
    assert old['B1']['preselected_630804']=='protect'
    assert d['counts']=={'new':14,'held':50,'prior':10}
    jobs={};blocked={}
    for k,f in sorted(r2['gate'].items()):
        if not f['admissible_R2']:
            blocked[k]=f['reason'];continue
        o=J/k;ref=read(o/'receipt.json');s=read(o/'split.json')
        assert sha(o/'split.json')==r1['parents'][k]['split_sha256']==ref['split_sha256']
        current={x['option'] for x in old['B1']['assignments'] if x['parent']==k}
        room=[e['design'].split('/')[-1] for e in d['entries'] if e['stage']=='B1' and e['status']=='held' and e['design'].startswith(k+'/')]
        actions=[2] if 'wait' in current else [0,1]
        assert all(['quick_reload','protect','wait'][m] in room for m in actions)
        t=s['fork_s'];pub=r1['parents'][k]['prior_forecast']
        c=s['pre_action_public'];m=Margin(**r1['calibration']['frozen'])
        rot=rotation(np.load(o/'common/trajectory.npz')['control'][-1].astype(float))
        bias=read(OUT/'b1-timing-admission.json')['calibration']['signed_median_body_m']
        decision=screen(c['target'],m,t,pub,c['v_ref'],rot,s['registered_fork_s']+11,bias)
        if not decision['eligible']:blocked[k]=decision['reason'];continue
        if actions==[2]:
            admission=wp['rows'][k]
            if not admission['eligible_R1'] or f['unchanged_timed_references']!=2:
                blocked[k]='wait or matched quick not qualified';continue
            decision=admission['causal']
        else:
            # Previous protect is frozen. Cross-check the body-frame release at actual decision states.
            assert current=={'quick_reload','protect'}
            for h in ('loaded','fresh'):
                root=o/(h+'-0');rr=read(root/'result.json')
                first=next(e for e in rr['events'] if e['event']=='support_commit')
                assert TARGET in first['pair'] and abs(first['t']-decision['prior_commit_s'])<=m.tolerance_s
                sw=next(a for a in read(root/'b0-swings.json') if a['leg']==TARGET and a['time_s']>=t)
                n=np.asarray(sw['nominal']);mask=(True,)*4
                for mode in (QUICK,PROTECT):
                    cmd=translate(mode,.05,[0.,0.],mask,target=c['target'])
                    delta=resolved_offset(TARGET,n,rot,*cmd,c['target']['xy'] if mode==QUICK else None)[0]
                    xy=target_candidate(mode,.05,[0.,0.],mask,c['target'],TARGET,n,rot)
                    assert max(abs(xy-(n+delta)[:2]))<1e-10 and cmd[1][3]==(.09 if mode==PROTECT else .07)
        jobs[k]=dict(parent=k,source_receipt_sha256=sha(o/'receipt.json'),original_split_sha256=sha(o/'split.json'),
            seed=ref['parent']['seed'],case='A',material=ref['parent']['material'],split='development',modes=actions,
            paired=['loaded','fresh'],forecast=decision,expected_fault='joint travel near the return, late support or missed RR footprint',
            prerequisite='protect only after matched quick achieves both original route and actual RR; otherwise leave unissued' if actions==[0,1] else 'timed quick comparator unchanged by new WBC predicate',
            name=k.replace('rv3-value-','next-b1-reach-'))
    budget=read(CFG/'next-evidence-v2.json')['budget_caps_not_quotas']
    assert d['by_stage']['B1']['new']+sum(2*len(a['modes']) for a in jobs.values())<=budget['B1_repaired_task_24s']
    script_digests={f.name:sha(f) for f in [R/'wbc.py',R/'wait.py',R/'branch.py',R/'register.py',ROOT/'scripts/w63/causal/confirmation.py',ROOT/'scripts/w63/next/target_timing.py',ROOT/'scripts/w63/next/contact.py']}
    receipt=dict(schema='w63-v2-remaining-B1',created=now(),base='b5bdfcf56b361b2661f47e962679386276d13de5',
        v2_sha256=sha(CFG/'next-evidence-v2.json'),gates={n:sha(OUT/n) for n in ('repair-wbc-admission.json','repair-wait-screen.json','b1-timing-admission.json','r6-registration.json')},
        source_digests=script_digests,previous=d['counts'],previous_prefixes=d['prefix_acquisitions'],prior_B1=8,
        authorized=jobs,blocked=blocked,controller='Only the registered 50 ms lookahead WBC correction. Activation after the unchanged matched split. No new grid of settings.',
        scoring='24 s from causal FR registration incl. common. Separate route, local event and hard-row qualification. Compare work only on matched route completions. No paired quick repetitions.',
        rng='Original A parent default_rng(seed) for the entry; identical loaded and fresh forks, no query draws.',
        deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    if ADMISSION.exists():raise FileExistsError(ADMISSION)
    write(ADMISSION,receipt)
    print(now(),[(key,row['modes']) for key,row in jobs.items()],blocked)
if __name__=='__main__':prepare()
