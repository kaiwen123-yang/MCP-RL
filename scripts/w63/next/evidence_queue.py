"""Account for the finite v2 design from source receipts and live issue identities.
A design position is not a ticket. Only the already frozen timing runner owns B1 issuance.
"""
from collections import Counter
from pathlib import Path
from w63.next.registry import CFG,OUT,J,ROOT,read,sha
from w63.next.admit import RUN,POOL,name,SOURCE
DROOT=ROOT.parent/'MCP-RL-w63-next-runtime/work/w63/jobs'

def account():
    protocol=read(CFG/'next-evidence-v2.json');c=protocol['budget_caps_not_quotas']
    reg=read(OUT/'r6-registration.json');g=read(OUT/'b1-timing-admission.json')
    assert reg['configuration_sha256']==sha(CFG/'next-evidence-v2.json') and reg['cumulative_budget']==c
    caps=dict(B1=c['B1_repaired_task_24s'],B2=c['B2_D_E30'],B3=c['B3_C_24s'],B4=c['B4_perf_E30'],
              Bplus=c['Bplus_same_case_new_E60'],C=c['C_max_24s'])
    assert sum(caps.values())==c['total_branch_or_stage_max_excluding_source_prefix']
    entries=[];ready=[]
    def add(stage,label,n,status,reason,**facts):
        entries.append(dict(stage=stage,design=label,positions=n,status=status,reason=reason,**facts))
    def old(job):
        r=read(J/job/'receipt.json')
        f=Path(r.get('native_result') or r['original']);digest=r.get('native_sha256') or r['original_sha256']
        assert sha(f)==digest
        return r,digest
    r2=read(OUT/'r2-gate.json');certs=read(OUT/'r2-certificates.json')
    matrices={s:item['verdict'] for item in certs['rv3'].values() for s in item['sources']}
    for arm in reg['B1']['assignments']:
        p=arm['parent'];action=arm['option'];mark=p+'/'+action;gate=g['evidence'][p]
        if action!='quick_reload' or not gate['eligible']:
            mode=2 if action=='wait' else 0
            cause=sorted({matrices[k] for k in (p+'/loaded-'+str(mode),p+'/fresh-'+str(mode)) if k in matrices})
            if action=='wait':
                why='No qualified new wait controller for the original failed support window'
            elif not gate['eligible']:why=gate['reason']
            else:why='No new qualified execution change for this action'
            add('B1',mark,len(arm['paired_histories']),'held',why,prior_matrix_verdicts=cause,
                prior_pair_passed=all(b['success'] for b in read(J/p/'receipt.json')['branches'] if b['mode']==mode))
            continue
        j=name(p);folder=RUN/j;lease=POOL/('w63-'+j+'.json')
        if not (folder/'acquisition.json').exists() and not lease.exists():
            ready.append(p)
        for hist in arm['paired_histories']:
            issue=folder/(hist+'-issued.json')
            if issue.exists():
                ticket=read(issue);assert ticket['parent']==p and ticket['source']==SOURCE and ticket['split']==sha(folder/'split.json')
                done=folder/'receipt.json'
                if done.exists():
                    b=next(x for x in read(done)['branches'] if x['history']==hist)
                    add('B1',mark+'/'+hist,1,'new','signed branch result',job=j,qualified=b['accepted'],
                        success=b.get('route_complete'),steps=b.get('physics_steps'),issue_sha256=sha(issue))
                else:add('B1',mark+'/'+hist,1,'new','issued without replacement',job=j,issue_sha256=sha(issue))
            elif (folder/'receipt.json').exists() or (lease.exists() and read(lease)['state']=='ended'):
                add('B1',mark+'/'+hist,1,'held','Prefix or branch stopped before issue. Do not reacquire.')
            else:add('B1',mark+'/'+hist,1,'ready' if p in ready else 'pending','Waiting for the unique paired acquisition')
    prior={}
    for key,proof in r2['reused_E30'].items():
        r,digest=old(key);assert proof['source_sha256']==digest and proof['bad_ticks']==0 and proof['passed']==r['passed']
        prior[(r['disturbance'],r['case'])]=(key,r['passed'])
    load=r2['old_base_load_B'];r,h=old(load['source']);assert h==load['source_sha256'] and r['passed']==load['passed']
    prior[('load','B')]=(load['source'],r['passed'])
    actual={}
    for p in DROOT.glob('next-*/dispatch.json'):
        d=read(p);stage={'B2':'B2','B+':'Bplus'}[d['stage']];key=(stage,d['disturbance'],d['case'])
        assert key not in actual
        f=p.parent/'receipt.json';r=read(f) if f.exists() else {}
        if r:assert r['source_commit']==d['source_commit'] and sha(Path(r['native_result']))==r['native_sha256']
        actual[key]=(p.parent.name,r)
    consumed=set()
    for stage,disturbances in [('B2',['nominal','delay-only','bias-only','load','friction','delay-bias','combined']),('Bplus',['nominal','delay-bias','combined'])]:
        for dist in disturbances:
            for case in ('B' if dist in ('load','friction') else 'AB'):
                key=stage,dist,case;label=dist+'-'+case
                if key in actual:
                    job,r=actual[key];consumed.add(key)
                    add(stage,label,1,'new','registered execution',job=job,success=r.get('passed'),steps=r.get('physics_steps'))
                elif stage=='B2' and (dist,case) in prior:
                    job,ok=prior[dist,case];add(stage,label,1,'prior','unchanged physical treatment',job=job,success=ok)
                elif stage=='Bplus' and dist=='nominal':
                    job=f'd2-queue-nominal-{case.lower()}-e60';r,h=old(job)
                    add(stage,label,1,'prior','existing nominal reference only, no new-version credit',job=job,success=r['passed'],sha256=h)
                else:
                    if stage=='Bplus':condition=actual.get(('B2',dist,case),(None,{}))[1].get('passed',False)
                    elif dist=='combined':condition=all(prior.get((k,case),(None,False))[1] for k in ('load','friction')) if case=='B' else True
                    else:condition=False
                    add(stage,label,1,'review' if condition else 'held','requires frozen new identity and matching gate' if condition else 'own predecessor not passed')
    assert consumed==set(actual)
    r4=read(OUT/'r4-clock.json');r5=read(OUT/'r5-gate.json');r3=read(OUT/'r3-views.json')['summary']
    clock=all(r4['grid'][k] is not None for k in ('old_event','directed_event'))
    plan=clock and r4['B3_eligible']
    add('B3','630801/63091 A+B, fixed and event planner',len(reg['B3']['parents'])*len(reg['B3']['arms']),
        'review' if plan else 'held','requires a frozen online runner' if plan else 'event-clock pair not identified or not admitted',coverage=r4['grid'])
    speed=r5['measured_end_to_end_speedup']
    fast=speed is not None and speed>=r5['candidate_threshold'] and r5['B4_admitted']
    add('B4','matched E30',caps['B4'],'review' if fast else 'held','requires frozen matched implementation' if fast else 'whole-route acceleration and isolation gate not passed',speedup=speed)
    diff=r3['choices_differ_from_shared']
    opportunity=min(diff['private_per_foot'],diff['reset'])>0
    add('C','up to six qualified parents, five views',c['C_max_parents']*len(protocol['C_arms']),'review' if opportunity else 'held',
        'needs matched independent practical value and a fixed executable contrast' if opportunity else 'no unique shared-address action vs private and reset',observations=r3['observations'],differences=diff)
    per_stage={}
    for stage,cap in caps.items():
        group=[e for e in entries if e['stage']==stage];n=Counter()
        for row in group:n[row['status']]+=row['positions']
        assert sum(n.values())==cap
        per_stage[stage]=dict(cap=cap,**n)
    totals=Counter()
    for row in entries:totals[row['status']]+=row['positions']
    return dict(schema='w63-v2-receipt-disposition',caps=caps,counts=dict(totals),by_stage=per_stage,
        runnable_timed_parents=ready,changes_requiring_new_implementation=[r['design'] for r in entries if r['status']=='review'],
        prefix_acquisitions=len(list(RUN.glob('next-*/acquisition.json'))),entries=entries,
        scope='The cap counts positions. Prior controls keep their original identity and do not consume new physical tickets. Held positions are not failures or a pending queue.')
if __name__=='__main__':
    from w63.next.registry import write
    a=account();write(ROOT/'work/auto/disposition.json',a)
    print(a['counts'],a['by_stage'],a['runnable_timed_parents'],a['changes_requiring_new_implementation'])
