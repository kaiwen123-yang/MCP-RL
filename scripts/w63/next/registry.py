"""Bind W63 next to immutable source receipts. No experiment is launched by registration."""
from pathlib import Path
from collections import Counter
import hashlib, json, subprocess, datetime
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[3]
W=ROOT.parent/'MCP-RL-w63/work/w63'
J=W/'jobs'
S=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63'
OUT=S/'reorientation-next'
CFG=ROOT/'experiments/terrain_memory/w63/reorientation'
BASE='631a7ea2d8510926c748c2aac168bbe263e1ef3f'
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def now():return datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def write(p,j):
    q=p.with_suffix('.pending')
    q.write_text(json.dumps(j,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    q.replace(p)
def registered_inputs():
    import torch
    reg=read(CFG.parent/'source-stance-v3/registration.json')['runtime_inputs']
    files={}
    for case,a in reg['W44_frozen_actors'].items():
        ck=Path(a['checkpoint']);assert sha(ck)==a['sha256']
        saved=torch.load(ck,map_location='cpu',weights_only=False)
        n=hashlib.sha256(json.dumps(saved['normalization'],sort_keys=True).encode()).hexdigest()
        assert n==a['normalizer_sha256']
        files[case+'/014737']=a['sha256'];files[case+'/normalization']=n
        record=ROOT.parent/'MCP-RL-w59'/S.parent.relative_to(ROOT)/'w56/f'/('F-'+case+'-r60')/'job.json'
        assert read(record)['checkpoint_sha256']==a['sha256']
        files[case+'/W56_parent']=sha(record)
        for k in ('Go2_XML','resolved_identity','original_contract','speed_cap_PANN_weights'):
            x=a[k];assert sha(Path(x['path']))==x['sha256'];files[case+'/'+k]=x['sha256']
        settings=ROOT/read(Path(a['original_contract']['path']))['reuse']['runtime_physics_ppo_and_task_settings']
        assert sha(settings)==a['physics_and_ppo_settings_sha256'];files[case+'/physics']=sha(settings)
    w=reg['PANN_prior'];assert sha(Path(w['path']))==w['sha256'];files['W61_weights']=w['sha256']
    files['W62_F_replay']=sha(ROOT.parent/'MCP-RL-w62/work/w62/w62-f16-world-response-v4/handover-replay.json')
    measured=sorted((ROOT.parent/'MCP-RL-w62-learning/work/w62/e-gpu-executed-response-v1/data').glob('*/*-measured.json'))
    assert measured
    files['W62_measured']={'n':len(measured),'ordered_sha256':hashlib.sha256(''.join(map(sha,measured)).encode()).hexdigest()}
    files['columns.so']=sha(ROOT/'work/w56-r60/columns.so')
    files['resume']={p.parent.name:sha(p) for p in sorted(J.glob('E3-*/checkpoint.pt'))}
    return files

def historical(jobs):
    old=Counter();receipts={};missing=[]
    for name,item in jobs.items():
        state=read(W/'state'/(name+'.json'))
        old[state['state']]+=1
        if item['state']!=state['state']:raise ValueError(name)
        p=J/name/'receipt.json'
        if p.exists():
            data=read(p);receipts[name]=sha(p)
        elif item['state']=='closed' and item.get('native_receipt'):missing.append(name)
    return dict(states=old,read_native_receipts=len(receipts),missing_declared=missing,
        digest_of_named_receipts=hashlib.sha256(json.dumps(receipts,sort_keys=True).encode()).hexdigest())

def register():
    reg=read(CFG/'next-evidence-v2.json')
    cap=reg['budget_caps_not_quotas']
    assert cap==read(CFG/'next-evidence-v1.json')['budget_caps_not_quotas']
    assert not reg['auto_enqueue'] and cap['total_branch_or_stage_max_excluding_source_prefix']==74
    idx=read(S/'index.json'); jobs=idx['jobs'];authority=historical(jobs)
    prior=registered_inputs()
    rows=[];panel=[]
    for f in sorted(J.glob('rv3-value-*/receipt.json')):
        r=read(f);meta=r['parent'];a=meta['material'];seed=meta['seed']
        assert r['split_sha256']==sha(f.parent/'split.json')
        assert r['rebuilt_sha256']==meta['native_prefix_sha256']
        rows.append(dict(material_cluster=a,seed=seed,case=r['case'],fork_s=r['fork_s'],
            native_prefix_sha256=r['rebuilt_sha256'],receipt_sha256=sha(f),split_sha256=r['split_sha256'],
            parent=r['id'],runtime=jobs[r['id']]['source_commit'],split='development'))
        for b in r['branches']:
            panel.append(dict(parent=r['id'],material=a,seed=seed,history=b['history'],option=b['option'],
                started=b['started'],complete=b['task_complete'] if b['started'] else None,
                reason=b['reason'],work_if_complete_J=b['work_J'] if b.get('task_complete') else None))
    assert len(rows)==8 and len(panel)==64
    pair_stats={}
    for mode in ('quick_reload','protect','wait','detour'):
        tab=Counter()
        for row in rows:
            pair={b['history']: b['complete'] for b in panel if b['parent']==row['parent'] and b['option']==mode}
            tab['unrun' if None in pair.values() else ('both_success' if all(pair.values()) else
                'loaded_only' if pair['loaded'] else 'fresh_only' if pair['fresh'] else 'both_fail')]+=1
        pair_stats[mode]=dict(tab,net_loaded_wins=tab['loaded_only']-tab['fresh_only'])
    old=read(OUT/'r2-gate.json')
    assert all(x['passed'] and not x['bad_ticks'] for x in old['reused_E30'].values())
    b1=[]
    for row in rows:
        a,s=row['material_cluster'],row['seed']
        actions={630801:['quick_reload'],630804:['quick_reload','protect']}.get(a,[])
        if (a,s) in ((630802,63091),(630803,63092)):actions=['wait','quick_reload']
        for m in actions:b1.append(dict(parent=row['parent'],option=m,paired_histories=['loaded','fresh']))
    assert len(b1)*2==cap['B1_repaired_task_24s']
    b2=[]
    for k in ('delay-bias-A','delay-bias-B','combined-A'):
        dist,case=k.rsplit('-',1)
        ref='w59-b3-'+case.lower()+'-original-e30-a01'
        attempt=ROOT.parent/'MCP-RL-w59'/S.parent.relative_to(ROOT)/'w59/attempts'/(ref+'.json')
        b2.append(dict(id='next-b2-bias-'+k.lower()+'-e30',case=case,disturbance=dist,seed=read(attempt)['seed'],
            source=ref,source_attempt_sha256=sha(attempt),material='tm02_anchor',split='development',
            prerequisite='delay-bias-A pass' if dist=='combined' else 'r2-gate eligible first pair',
            expected_failure='continuous joint reach, unrepresentable command or body height'))
    r=dict(schema='s1-w63-next-run-v2',review=BASE,at=now(),source_index=sha(S/'index.json'),prior=authority,
        configuration_sha256=sha(CFG/'next-evidence-v2.json'),cumulative_budget=cap,hold=['E3','F3'],
        deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False,inputs=prior,
        historical_development=rows,paired_original_endpoints=pair_stats,old_cells=panel,
        rng='rv3/P2 default_rng(initial_seed) for entry, MPPI SeedSequence([initial_seed, search serial]). D uses frozen W44 seed and deterministic policy mean.',
        comparison='Full route, then sum over 5 kHz samples of dt * sum_j abs(tau_j*qdot_j). No relative work advantage for incomplete pairs. Cluster by specimen, seeds paired. 5% practical target, no optional stopping.',
        support='201 samples at 5 kHz span 40 ms. Footprint overlap >=0.20, Fz>=1 N, no earlier intervention. Wait delayed 0.30–0.70 s on the same print.',
        B1=dict(preselected_630804='protect',basis='prior legal support transfer, no reliance on unverified clearance',assignments=b1,
            status='not issued, requires target and execution evidence, including allocation first fault'),
        B2=dict(controller=old['controller_hashes'],gate_sha256=sha(OUT/'r2-gate.json'),reused=list(old['reused_E30']),
            blocked=['combined-B: original load-B failed'],unchanged_failure=old['old_base_load_B'],conditional=b2),
        B3=dict(parents=['p2-ac-m630801-s63091-'+c for c in 'AB'],arms=['fixed','directed_event'],issued=False,
            reason='No complete decision snapshot or event horizon.'),
        B4='Conditional on measured end-to-end speed and isolation',Bplus='Only same case passed E30 plus video review',
        C='Not issued. Correct address must have unique reachable action value.',stage_A_new_robot=0)
    write(OUT/'r6-registration.json',r)
    print(now(),authority,pair_stats,flush=True)
if __name__=='__main__':register()
