"""Continue a verified, closed numerical episode on its own already leased A/B collector."""
import hashlib,json,os,runpy,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(os.environ.get('W61_EXACT_ROOT','/root/autodl-tmp/MCP-RL-w61-learning')).resolve()
SCI=ROOT/'scripts/w61/learning'
sys.path[:0]=[str(SCI),str(ROOT/'scripts/w61'),str(ROOT/'scripts'),str(ROOT/'src')]
import campaign
import resume_learning_batch as recovery
from s1_w59_learner_critic import file_digest

def run():
    driver=Path(sys.argv[1]).resolve()
    if Path(sys.argv[2]).resolve()!=campaign.SELF or sys.argv[3]!='paired' or sys.argv[-1]!='train':
        raise ValueError('In-lease continuation is scoped to the original formal paired training entry')
    method,seed,version=sys.argv[4],int(sys.argv[5]),int(sys.argv[6]);canonical=campaign.head_result(method,seed)/f'train-{version:03d}.json'
    original_case=campaign.case_rollouts;original_write=campaign.atomic_json;closed={}
    source=Path(recovery.__file__).resolve()
    def run_child(cmd,**kwargs):
        if cmd[5:7]!=[str(source),'collect']:raise ValueError('Unrecognized recovery worker command')
        return subprocess.run([*cmd[:5],str(driver),*cmd[6:]],**kwargs)
    recovery.subprocess=SimpleNamespace(run=run_child,STDOUT=subprocess.STDOUT)
    def continuation(m,s,v,c,role,group):
        first=original_case(m,s,v,c,role,group)
        if first['status']!='technical' or not first.get('raw'):return first
        raw=Path(first['raw'])
        witness=recovery.witness(raw)
        if witness is None:return first
        rec=campaign.head_result(m,s)/f'train-{v:03d}-{c}-within-lease.json'
        info=dict(case=c,method=m,seed=s,version=v,original_case_receipt={k:v for k,v in first.items() if k!='rows'},
            observed_before=first['observed'],finite_original_qp=witness,physical_group=list(group),
            original_process_closed=True,original_result_unix=(raw/'result.json').stat().st_mtime,
            continuation_requested_unix=time.time(),lease_slots=os.environ['W61_SLOTS'],new_lease=False,
            initial_actor_checkpoint_sha256=file_digest(campaign.head_runtime(m,s)/f'policy-{v:03d}.pt'),
            recovery_source_sha256=file_digest(source),admission_source_sha256=file_digest(Path(__file__)))
        original_write(rec,info)
        # The other case keeps its own CPUs. This one appends the original
        # recovery program's next preassigned episode using the identical actor.
        result=recovery.case_continuation(m,s,v,c,role,group)
        info.update(continuation_closed_unix=time.time(),status=result['status'],observed_after=result.get('observed'),
                    retained=result.get('closed_events_retained'),new_real=result.get('real_added'))
        first_new=sorted((campaign.head_runtime(m,s)/f'train-{v:03d}-{c}').glob('*solver-continuation/identity.json'))
        if first_new:
            info['next_worker_identity_unix']=first_new[0].stat().st_mtime
            info['closed_to_next_worker_s']=info['next_worker_identity_unix']-info['original_result_unix']
        original_write(rec,info);closed[c]=dict(case_receipt=str(rec),**info)
        return result
    def receipt(path,value):
        if Path(path)==canonical and closed:value=dict(value,within_lease_numerical_continuations=closed,additional_physical_leases=0)
        original_write(path,value)
    campaign.case_rollouts=continuation;campaign.atomic_json=receipt
    # Preserve the immutable material launcher including its own foreground
    # collection command, identity verification and native library path.
    sys.path.insert(0,str(driver.parent));sys.argv=[str(driver),*sys.argv[2:]]
    runpy.run_path(str(driver),run_name='__main__')

def evidence():
    from concurrent.futures import ThreadPoolExecutor
    root=campaign.SMALL;items=[]
    pool=ROOT.parent/'MCP-RL-w61-joint/work/w61/pool/jobs'
    for p in sorted(root.glob('*-s6*/train-[0-9][0-9][0-9].json')):
        final=campaign.read(p)
        if final.get('status')!='updated' or not final.get('numerical_continuation'):continue
        m,s,v=final['method'],final['seed'],final['version'];head=p.parent.name
        # Reconstruct from all existing data. No new episode is allowed in this read-only proof.
        dirs=[campaign.head_runtime(m,s)/f'train-{v:03d}-{c}' for c in campaign.CASES]
        original=[]
        for d in dirs:
            events=[r for ep in d.glob('*/events.jsonl') for r in campaign.batch_rows(ep.parent)]
            if len(events)!=campaign.BATCH:raise ValueError('Incomplete retained batch')
            original.append(events)
        ck=campaign.head_runtime(m,s)/f'policy-{v:03d}.pt'
        actor=__import__('torch').load(ck,map_location='cpu',weights_only=True)['actor_sha']
        all_ids=[];windows=[];cuts=[];count=0
        for c,d in zip(campaign.CASES,dirs):
            offset=0
            for ident in sorted(d.glob('*/identity.json'),key=lambda z:campaign.read(z)['episode']):
                ep=ident.parent
                rows,record,w=recovery.episode_rows(ep,m,s,v,c,actor,offset)
                all_ids.extend(r['event_id'] for r in rows);offset+=len(rows);count+=len(rows)
                if w:cuts.append((c,w['fingerprint'],w['boundary']['event_id'] if w.get('boundary') else None))
            fresh=sorted(d.glob('*solver-continuation/identity.json'))
            first=sorted(d.glob('*/result.json'))[0]
            if fresh:windows.append(dict(case=c,old_wait_s=fresh[0].stat().st_mtime-first.stat().st_mtime))
        h=hashlib.sha256('\n'.join(all_ids).encode()).hexdigest()
        if h!=final['data_hash'] or len(set(all_ids))!=2*campaign.BATCH:raise ValueError('The retained update differs')
        items.append(dict(head=head,version=v,sha256=h,distinct=count,actor=actor,scientific_cuts=cuts,prior_gaps=windows))
    if not items:raise ValueError('No real prior numerical continuation available')
    out=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/learning/w61-e-execution-speed-v2'
    path=out/'within-pair-reference.json'
    original_hash=file_digest(Path(__file__))
    campaign.atomic_json(path,dict(reconstructed=items,all_match_registered_data_hash=True,new_physics=0,new_training=0,
                                  start_condition='Existing finite saved WBC/MPC max-iterations recovery only; same original slot and policy',
                                  wrapper_sha256=original_hash,recovery_source_sha256=file_digest(Path(recovery.__file__))))
    target=ROOT/'work/w61/learning/execution-speed-v2'/('within-pair-'+original_hash[:16]+'.py')
    if target.exists() and file_digest(target)!=original_hash:raise ValueError('Immutable wrapper changed')
    if not target.exists():target.write_bytes(Path(__file__).read_bytes())
    marker=pool.parent/'e-within-pair-execution.json'
    campaign.atomic_json(marker,dict(wrapper=str(target),sha256=original_hash,reference=str(path),registered_unix=time.time()))
    print([(i['head'],i['version'],i['prior_gaps']) for i in items],flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--evidence']:evidence()
    else:run()
