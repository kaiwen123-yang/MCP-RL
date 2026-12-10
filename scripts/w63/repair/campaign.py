"""Finite, event-driven receipt and release processing. No calendar or scheduler service."""
import os, sys, ctypes, fcntl, select, time, subprocess as sp, traceback
from collections import Counter
from pathlib import Path
from w63.next.registry import ROOT,OUT,read,write,sha,now
from w63.next.autonomy import publish,HISTORY,REL,counts
from w63.next.evidence_queue import account
from w63.next.reconcile import prove,api
from w63.repair.register import ADMISSION
from w63.repair.evidence import NEW,RUNTIME,TMP,TAG,metrics,LABEL,RUN_SHA
from w63.repair.launch import POOL
REG=read(ADMISSION)
JOBS={j['name']:j for j in REG['authorized'].values()}
RECEIPT=OUT/'repair-results.json'
FLAGS=dict(deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
def report():
    state={}
    for j,reg in JOBS.items():
        p=NEW/j;lock=POOL/('w63-'+j+'.json')
        lease=read(lock) if lock.exists() else {}
        ended=lease.get('state')=='ended'
        acq=p/'acquisition.json';receipt=p/'receipt.json'
        if acq.exists():
            src=read(acq);assert src['source_commit']==RUN_SHA and src['registration_sha256']==sha(ADMISSION)
        issued=[];pairs=[];clocks={}
        for mode in reg['modes']:
            pair=p/f'pair-{mode}.json'
            if pair.exists():
                cached=TMP/(j+f'-pair-{mode}.json')
                if not cached.exists():
                    try:write(cached,metrics(p,mode))
                    except (AssertionError,ValueError,KeyError,OSError) as e:
                        (TMP/(j+f'-reduction-{mode}.log')).write_text(traceback.format_exc())
                        write(cached,dict(job=j,option=LABEL[mode],unresolved=type(e).__name__,raw=read(pair),branches=[],qualified=False))
                pairs.append(read(cached))
            for h in reg['paired']:
                key=f'{h}-{mode}';issue=p/(key+'-issued.json')
                if issue.exists():
                    row=read(issue);assert row['source']==RUN_SHA and row['split']==sha(p/'split.json')
                    issued.append(key);live=p/key/'live.json'
                    if live.exists():clocks[key]=read(live)['physical_s']
        rec=read(receipt) if receipt.exists() else None
        if rec:assert rec['issued']==len(issued) and rec['source_commit']==RUN_SHA
        remote=TMP/(j+'.remote.json')
        delivered=read(remote) if remote.is_file() else None
        if delivered:assert delivered['receipt_sha256']==sha(receipt)
        state[j]=dict(lease=lease.get('state'),exit_code=lease.get('exit_code'),acquired=acq.exists(),
            issued=issued,written_s=clocks,pairs=pairs,finished=ended,delivery=delivered,
            outcome=rec['status'] if rec else 'technical_interruption' if ended else 'active',
            receipt_sha256=sha(receipt) if rec else None,physics_steps=rec['physics_steps'] if rec else None,
            prefix_steps=rec['acquisition_steps']+rec['common_steps'] if rec else None)
    return state

def disposition(state):
    x=account();old=x['entries'];rows=[]
    mapping={r['parent']+'/'+LABEL[m]:(j,m) for j,r in JOBS.items() for m in r['modes']}
    for e in old:
        key=e['design']
        if e['stage']!='B1' or key not in mapping:
            rows.append(e);continue
        assert e['status']=='held' and e['positions']==2
        j,m=mapping[key];s=state[j]
        for h in ('loaded','fresh'):
            ident=h+'-'+str(m)
            actual=ident in s['issued']
            if actual:st,why='new','issued once on the frozen repair split'
            elif s['finished']:st,why='held',s['outcome']
            else:st,why='pending','same-parent quick pair must pass before protect' if m==1 else 'awaiting original split'
            rows.append(dict(stage='B1',design=key+'/'+h,positions=1,status=st,reason=why,job=j,branch=ident))
    assert len({(r['stage'],r['design']) for r in rows})==len(rows)
    sums=Counter();by={}
    for stage,cap in x['caps'].items():
        agg=Counter()
        for e in rows:
            if e['stage']==stage:agg[e['status']]+=e['positions']
        assert sum(agg.values())==cap
        sums.update(agg);by[stage]=dict(cap=cap,**agg)
    assert sums['new']==REG['previous']['new']+sum(len(r['issued']) for r in state.values())
    x.update(entries=rows,counts=dict(sums),by_stage=by,prefix_acquisitions=x['prefix_acquisitions']+sum(s['acquired'] for s in state.values()),
             repair_registration=sha(ADMISSION),updated_scope='Prior completed identities retained. Only recorded new issue files consume the remaining B1 positions.')
    return x

def record(key,body):
    t=HISTORY.read_text();ident='w63-repair/'+key
    if ident in t:return
    stamp=now()
    txt=f"### {stamp[:10]} 北京时间 · B1 修正执行\n\n事件 ID `{stamp[:10].replace('-','')}/{ident}`。{stamp[11:19]}，{body} [分支明细](../{REL.as_posix()}/repair-results.json)。\n\n"
    HISTORY.write_text(t.replace('\n\n','\n\n'+txt,1))

def snapshot(state,done):
    ledger=disposition(state);index=read(OUT/'index.json')
    completed=[j for j in index['closed'] if not j['job'].startswith('next-b1-reach-')]
    for j,s in state.items():
        for pair in s['pairs']:
            for b in pair['branches']:
                completed.append(dict(job=j+'/'+b['history']+'-'+str(b['mode']),stage='B1',passed=b['route_complete'],
                    local_pass=b.get('local_pass'),qualified=b['accepted'],steps=b['query_steps'],
                    receipt='repair-results.json',release_confirmed=bool(s['delivery'])))
            if pair.get('unresolved'):
                record(j+'/'+pair['option']+'/unresolved',f"{j} {pair['option']} 原件已保留，归约未通过，不作成功判定。")
            else:
                applied=[v.get('wbc',{}).get('modified',0) for v in pair['branches']]
                record(j+'/'+pair['option'],f"{j} 的 {pair['option']} 已结束，路线完成 {pair['completed_routes']}/2，局部动作兑现 {pair['local_hits']}/2，配对资格 {pair['qualified']}。两个历史实际查询子步为 {pair['steps']}，WBC 修改拍数为 {applied}。")
        if s['delivery']:
            record(j+'/delivery',f"{j} 已核实 {len(s['delivery']['assets'])} 件原件，共 {s['delivery']['bytes']:,} B。")
        if s['finished'] and not s['receipt_sha256']:record(j+'/interruption',f"{j} 在封口前中断，保留已发身份及最后时钟，不重新取前缀。")
    active=[dict(job=j,lease=s['lease'],issued=s['issued'],written_s=s['written_s']) for j,s in state.items() if not s['finished']]
    index.update(at=now(),phase='settled' if done else 'B1 repair in progress' if active else 'awaiting remote verification',
        issued=counts(ledger),current_evidence_counts=ledger['counts'],source_prefixes_acquired=ledger['prefix_acquisitions'],
        in_flight=active,closed=completed,tmux=[] if done else ['w63-repair-delivery']+['w63-repair-'+JOBS[q['job']]['parent'].removeprefix('rv3-value-') for q in active],
        repair=dict(source=RUN_SHA,admission='repair-admission.json',first_window='repair-first-contact.json',results='repair-results.json',
            publication='https://github.com/kaiwen123-yang/MCP-RL/releases/tag/'+TAG if any(r['delivery'] for r in state.values()) else None),
        stopped_by_evidence={e['stage']+' '+e['design']:e['reason'] for e in ledger['entries'] if e['status'] in ('held','review')},
        enabled_pending=[e['design'] for e in ledger['entries'] if e['status']=='pending'])
    write(OUT/'v2-disposition.json',ledger);write(OUT/'index.json',index)
    write(RECEIPT,dict(at=index['at'],source=RUN_SHA,prior_new=14,scope='Route completion and target realization are separate. No relative savings on incomplete pairs.',
        phase=index['phase'],jobs=state,issued=index['issued'],new_training_updates=0,**FLAGS))
    if done:
        record('settled',f"修正队列已结算，累计已发 {ledger['counts']['new']}/74。完成、失败和未发逐项保留，未重发历史任务。")
    publish([OUT/'v2-disposition.json',OUT/'index.json',RECEIPT,HISTORY],'S1 W63: '+('settle reach and wait pairs' if done else 'update native repair events and publication'))

def signature(state):
    return tuple((j,s['lease'],tuple(s['issued']),len(s['pairs']),s['outcome'],bool(s['delivery'])) for j,s in state.items())

def supervise():
    # Events on closed files wake this single finite process. No calendar tasks are installed.
    lib=ctypes.CDLL(None,use_errno=True)
    fd=lib.inotify_init1(os.O_CLOEXEC|os.O_NONBLOCK)
    if fd<0:raise OSError(ctypes.get_errno(),'inotify')
    for path in [POOL,TMP]+[NEW/j for j in JOBS]:
        if lib.inotify_add_watch(fd,os.fsencode(path),0x80|0x8)<0:raise OSError(ctypes.get_errno(),str(path))
    last=None;children={};backoff={};attempts=Counter();status=TMP/'controller.json'
    while True:
        try:
            state=report()
            for j,proc in list(children.items()):
                if proc.poll() is None:continue
                del children[j]
                if proc.returncode and not state[j]['delivery']:
                    attempts[j]+=1;backoff[j]=time.monotonic()+min(600,20*2**min(5,attempts[j]))
                    print(now(),'unconfirmed delivery',j,proc.returncode,flush=True)
            for j,s in state.items():
                if s['finished'] and s['receipt_sha256'] and not s['delivery'] and j not in children and time.monotonic()>=backoff.get(j,0.):
                    with (TMP/(j+'.upload.log')).open('ab') as stream:
                        children[j]=sp.Popen([sys.executable,'-B','-u','-m','w63.repair.evidence','upload',j],cwd=ROOT,stdout=stream,stderr=sp.STDOUT)
                    print(now(),'publish only',j,flush=True)
            done=not children and all(q['finished'] and (bool(q['delivery']) if q['receipt_sha256'] else q['exit_code'] not in (None,0)) for q in state.values())
            if done:
                remote=[q['delivery'] for q in state.values() if q['delivery']]
                if remote:
                    live=api('releases/tags/'+TAG)
                    for out in remote:prove(out['assets'],live)
            changed=signature(state)!=last
            if changed or done:
                snapshot(state,done);last=signature(state)
                print(now(),last,flush=True)
            summary=dict(at=now(),state='settled' if done else 'running',issued=counts(disposition(state)),jobs=state,
                publication_processes={k:v.pid for k,v in children.items()},historical_network_failures=dict(attempts),**FLAGS)
            if done:summary['remote_verified_head']=sp.check_output(['git','rev-parse','origin/main'],text=True).strip()
            write(status,summary)
            if done:break
        except (sp.CalledProcessError,OSError) as exc:
            print(now(),'pending transport or file',str(exc).split('?')[0][:200],flush=True)
            time.sleep(25)
        # Do not wake on writes to our own state. Retain a completion watchdog for failed child processes.
        while select.select([fd],[],[],0)[0]:os.read(fd,262144)
        select.select([fd],[],[],25)
if __name__=='__main__':
    with (TMP/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        supervise()
