"""W63 finite continuation. Monotone issue ledger, independent evidence upload and one Git writer."""
import json, hashlib, os, sys, time, subprocess as sp, fcntl, traceback
from pathlib import Path as P
from collections import Counter
from w63.next.admit import dispatch,name,POOL,SOURCE,RUN,RT
from w63.next.registry import ROOT,OUT,CFG,read,write,now,sha
from w63.next.paired_evidence import short_result,stats
from w63.next.evidence_queue import account
from w63.next.reconcile import TMP,prove,api
REL=OUT.relative_to(ROOT)
HISTORY=ROOT/'docs/S1_DAILY_WORKLOG.md'
GATE=read(OUT/'b1-timing-admission.json')
ALL={name(k):x for k,x in GATE['evidence'].items() if x['eligible']}
DROOT=ROOT.parent/'MCP-RL-w63-next-runtime/work/w63/jobs'
FLAGS=dict(deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
def git(*a):return sp.check_output(['git',*a],cwd=ROOT,text=True).strip()
def publish(files,message):
    files=[str(p.relative_to(ROOT)) for p in files]
    git('add','--',*files)
    changed=git('diff','--cached','--name-only').splitlines()
    if set(changed)-set(files):raise ValueError('Unrelated staged changes')
    if changed:git('commit','-m',message,'--',*files)
    git('fetch','--no-tags','origin','main')
    if git('rev-parse','HEAD')!=git('rev-parse','origin/main'):
        if sp.run(['git','merge-base','--is-ancestor','HEAD','origin/main'],cwd=ROOT).returncode==0:
            git('merge','--ff-only','origin/main')
        elif sp.run(['git','merge-base','--is-ancestor','origin/main','HEAD'],cwd=ROOT).returncode:
            # A concurrent journal update is integrated normally. No reset, checkout of user files, or force push.
            git('merge','--no-edit','origin/main')
        git('push','origin','HEAD:main')
    git('fetch','--no-tags','origin','main')
    for f in files:
        if git('rev-parse','HEAD:'+f)!=git('rev-parse','origin/main:'+f):raise ValueError('Git verification '+f)
    print(now(),'verified',git('rev-parse','HEAD'),message,flush=True)
def log(event,body):
    text=HISTORY.read_text()
    code='w63-v2/'+event
    if code in text:return
    tm=now();entry=f"### {tm[:10]} 北京时间 · B1 自动执行\n\n事件 ID `{tm[:10].replace('-','')}/{code}`。{tm[11:19]}，{body}\n\n"
    HISTORY.write_text(text.replace('\n\n','\n\n'+entry,1))
def counts(ledger=None):
    x=ledger if ledger is not None else account()
    actual={k:v.get('new',0) for k,v in x['by_stage'].items()}
    return dict(**actual,total=sum(actual.values()),cap=sum(x['caps'].values()),unique_prefixes=x['prefix_acquisitions'])
def current():
    jobs={}
    for j in ALL:
        folder=RUN/j;lease=POOL/('w63-'+j+'.json')
        p=read(lease) if lease.exists() else {}
        clocks={h:read(folder/h/'live.json')['physical_s'] for h in ('support','common','loaded-0','fresh-0') if (folder/h/'live.json').exists()}
        jobs[j]=dict(lease=p.get('state'),exit=p.get('exit_code'),written_clocks=clocks,sealed=(folder/'receipt.json').exists(),
                    remote=(TMP/(j+'.remote.json')).exists(),admitted=(folder/'acquisition.json').exists())
    return jobs
def eligible_followup(ledger=None):
    x=ledger if ledger is not None else account()
    return {r['stage']+' '+r['design']:r['reason'] for r in x['entries'] if r['status'] in ('held','review')}
def update_index(jobs,complete=False):
    p=OUT/'index.json';doc=read(p)
    ledger=account()
    write(OUT/'v2-disposition.json',ledger)
    doc.update(disposition='v2-disposition.json',current_evidence_counts=ledger['counts'],
        enabled_pending=ledger['runnable_timed_parents'],review_needed=ledger['changes_requiring_new_implementation'])
    doc.update(at=now(),scope='D57 event snapshot. Native per-job receipts own the final times. Previous denominators preserved.',
        issued=counts(ledger),b1_source=SOURCE,source_prefixes_acquired=ledger['prefix_acquisitions'],
        b1_jobs=jobs,stopped_by_evidence=eligible_followup(ledger),phase=('settled' if not doc['review_needed'] else 'published; new executable qualification needed') if complete else 'B1 active or awaiting verified publication',
        in_flight=[dict(job=j,**s) for j,s in jobs.items() if not s.get('not_issued') and not s['sealed'] and s.get('lease')!='ended'],
        paired_history_comparison='b1-paired.json',b1_local_evidence='b1-native.json',e60_analysis='e60-native.json',**FLAGS)
    doc['closed']=[r for r in doc['closed'] if not r['job'].startswith(('next-bplus-','next-b1-'))]
    for r in read(OUT/'e60-native.json')['jobs']:
        doc['closed'].append(dict(job=r['job'],passed=r['passed'],physical_s=r['simulation_s'],steps=r['steps'],
          receipt=r['job'].replace('next-','')+'.json',release_assets=r['asset_count'],release_B=r['released_bytes']))
    doc['b1_evidence']=[f.name for f in sorted(OUT.glob('b1-timed-*.json'))]
    for j in sorted(jobs):
        path=OUT/(j.removeprefix('next-')+'.json')
        if not path.is_file() or not jobs[j]['sealed']:continue
        result=read(path)
        for b in result['branches']:
            doc['closed'].append(dict(job=j+'/' + b['history'],stage='B1',passed=b.get('route_complete'),
                accepted=b.get('accepted'),steps=b.get('physics_steps'),receipt=path.name,
                evidence='same-parent shared prefix reported separately',release_confirmed=jobs[j]['remote']))
    doc['tmux']=['w63-autonomous-chain'] if not complete else []
    doc['b1_release']='https://github.com/kaiwen123-yang/MCP-RL/releases/tag/s1-w63-next-b1-20261210' if any(x['remote'] for x in jobs.values()) else None
    write(p,doc)
def export(jobs,finished):
    files=[OUT/'index.json',OUT/'v2-disposition.json',OUT/'b1-paired.json',HISTORY];rows=[];changes=[]
    for j,s in jobs.items():
        p=RUN/j;remote=TMP/(j+'.remote.json');out=OUT/(j.removeprefix('next-')+'.json')
        if not s['sealed'] and s['lease']!='ended':continue
        if s['sealed']:
            try:
                r=short_result(p)
            except (AssertionError,ValueError,KeyError,FileNotFoundError) as exc:
                raw=read(p/'receipt.json')
                r=dict(job=j,source=SOURCE,receipt_sha256=sha(p/'receipt.json'),status='native_reduction_unresolved',
                    issued=raw['issued'],branches=[],query_steps=raw['query_steps'],do_not_reissue=True,
                    unresolved=type(exc).__name__)
                (TMP/(j+'.analysis-error')).write_text(traceback.format_exc())
        else:
            r=dict(job=j,status='technical_interruption',branches=[],issued=len(list(p.glob('*-issued.json'))),last_clocks=s['written_clocks'],
               exit=s['exit'],source=SOURCE,do_not_reissue=True)
        rows.append(r)
        if remote.exists():
            a=read(remote);assert a['receipt_sha256']==r['receipt_sha256']
            r.update(delivery=a)
        if not out.exists() or read(out)!=r:
            write(out,r)
            count=sum(v.get('route_complete',False) for v in r['branches'])
            state='delivery' if remote.exists() else 'result'
            assets=f"原件 {len(a['assets'])} 件、{a['bytes']:,} B 已按 ID、大小、摘要和 URL 核验。" if remote.exists() else '原件独立排队发布。'
            log(j+'/'+state,f"任务 {j}，冻结版本 {SOURCE[:12]}。状态 {r['status']}，完整路线 {count}/{r['issued']}，查询物理子步 {r.get('query_steps')}。{assets} [逐项回执](../{REL.as_posix()}/{out.name})。")
            changes.append(j+'/'+state)
        files.append(out)
    summary=stats(rows);summary['unsealed_or_not_issued']=2*len(ALL)-sum(len(x['branches']) for x in rows)
    summary['review_scope']='Four development parents, three material clusters. Unrun cases retain their original eligibility status.'
    write(OUT/'b1-paired.json',summary)
    update_index(jobs,finished)
    if finished:
        log('settled',f"四个父的 B1 状态均已结算。与原 quick 比较，双成功 {summary['route_pairs']['both_pass']}，仅新版本成功 {summary['route_pairs']['new_only']}，仅旧版本成功 {summary['route_pairs']['old_only']}，双败 {summary['route_pairs']['both_fail']}，未观测 {summary['route_pairs']['not_observed']}。机械功只在整程共同成功对上比较。阶段 C 仍缺正确地址独有的决策收益，旧 E3/F3 保持暂停。[配对结果](../{REL.as_posix()}/b1-paired.json)。")
    if finished and len(rows)==len(ALL) and all(x.get('status')=='pair_verified' for x in rows):
        from w63.next.b1_outcomes import compare
        analysis=OUT/'b1-outcomes.json'
        if not analysis.exists() or read(analysis)['all_results_by']!=max(read(RUN/j/'receipt.json')['finished'] for j in jobs):
            write(analysis,compare())
        files.append(analysis)
    publish(files,'S1 W63: '+(', '.join(changes) or ('settle bounded queue' if finished else 'checkpoint registered parents')))
def loop():
    tracked=TMP/'supervisor.json'
    print(now(),'controller started',git('rev-parse','HEAD'),counts(),flush=True)
    active={};backoff={};next_try={};last=None
    while True:
        try:
            jobs=current()
            if any(not row['admitted'] and row['lease'] is None for row in jobs.values()):
                decision=dispatch();jobs=current()
                if decision in ('pilot_stopped','local_gate_failed'):
                    for state in jobs.values():
                        if state['lease'] is None and not state['admitted']:state['not_issued']=decision
            for j,child in list(active.items()):
                if child.poll() is None:continue
                del active[j]
                if child.returncode==0:
                    backoff.pop(j,None)
                    next_try.pop(j,None)
                else:
                    backoff[j]=backoff.get(j,0)+1
                    next_try[j]=time.monotonic()+min(600,20*2**min(backoff[j],5))
                    print(now(),j,'publication incomplete, recheck remote before continuing',child.returncode,flush=True)
            for j,s in jobs.items():
                if s['sealed'] and s['lease']=='ended' and not s['remote'] and j not in active and time.monotonic()>=next_try.get(j,0):
                    with (TMP/(j+'.delivery.log')).open('ab') as stream:
                        active[j]=sp.Popen([sys.executable,'-B','-u','-m','w63.next.reconcile',j],cwd=ROOT,stdout=stream,stderr=sp.STDOUT)
                    print(now(),'queued evidence',j,flush=True)
            state=dict(at=now(),jobs=jobs,issued=counts(),retrying={k:v for k,v in backoff.items() if not jobs[k]['remote']},postprocess_pids={j:p.pid for j,p in active.items()},**FLAGS)
            write(tracked,state)
            fingerprint=tuple((j,x['sealed'],x['lease'],x['remote']) for j,x in jobs.items())
            finished=all(x.get('not_issued') or (x['lease']=='ended' and (x['remote'] if x['sealed'] else x['exit'] not in (None,0))) for x in jobs.values()) and not active
            if finished:
                all_uploads=[read(TMP/(n+'.remote.json')) for n in ALL if (TMP/(n+'.remote.json')).exists()]
                if all_uploads:
                    live=api('releases/tags/s1-w63-next-b1-20261210')
                    for item in all_uploads:prove(item['assets'],live)
            if last!=fingerprint or finished:
                export(jobs,finished);last=fingerprint
                print(now(),'issue and delivery state',fingerprint,flush=True)
            if finished:
                state.update(state='settled',final_commit=git('rev-parse','HEAD'));write(tracked,state);break
        except (sp.CalledProcessError,OSError) as e:
            print(now(),'control-plane operation pending',str(e)[:280],flush=True)
        time.sleep(25)
if __name__=='__main__':
    with (TMP/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        loop()
