"""Bounded, dependency-driven runners for immutable S6 plans on D57. No wall-clock limit."""
from p06.common import *
import time,fcntl
def prereq(name):
    task=PREFIX+name
    f=POOL/(task+'.json')
    if not f.exists():return False
    j=read(f)
    if j['state']!='ended':return False
    root,r=complete(task)
    check(r['id']==task and r.get('ok'),'invalid predecessor')
    return True
def inspect(row):
    key=PREFIX+row['id'];f=POOL/(key+'.json')
    if not f.exists():return
    j=read(f);path=W/key
    check(j['job']==key and Path(j['runtime'])==ROOT and j['command'][1:]==['-B','-u','-m',row['module'],*row['args']],'lease drift')
    row['state']=j['state']
    if (path/'live.json').is_file():
        a=read(path/'live.json')
        row['live']={k:a[k]for k in ('update','step','at','phase','elapsed_s','samples_s','reserved','decisions_s','last_update_s','actor_delta','peak_mb','optimizer_steps')if k in a}
    if j['state']!='ended':return
    check(j['exit_code']==0,'W61 exit '+str(j['exit_code']))
    d,r=complete(key)
    check(d==path and all(sha(d/u)==v for u,v in r['files'].items()),'artifact digest')
    row.update(state='done',receipt=sha(d/'receipt.json'))
def main(line):
    if line=='night':
        from p06.night import loop
        return loop()
    if line=='watch':
        from p06.watch import monitor
        return monitor()
    key=revision()
    check(ROOT.name=='MCP-RL-p04-'+key[:12] and os.environ['TMUX'] and os.environ['CODEX_HOOK']=='0','identity')
    plan=read(HERE/(line+'.json'));dest=W/('S6-'+line)
    dest.mkdir(exist_ok=True)
    guard=(dest/'runner.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status=dest/'status.json';jobs=plan['jobs']
    check(len(set(t['id']for t in jobs))==len(jobs) and plan['width']>=1,'invalid plan')
    doc=read(status)if status.exists()else dict(source=key,started=now(),line=line,deadline=None,plan_sha=sha(HERE/(line+'.json')),
        rows={r['id']:dict(r,state='pending')for r in jobs})
    check(doc['plan_sha']==sha(HERE/(line+'.json'))and doc['source']==key,'scope drift')
    rows=doc['rows'];procs={}
    while True:
        for name,row in rows.items():
            if row['state']in ('failed','done','blocked'):continue
            try:
                inspect(row)
                if row['state']=='issued'and name in procs and procs[name].poll()is not None:
                    raise RuntimeError('launch returned without registered lease')
            except Exception as exc:
                row.update(state='failed',error=repr(exc))
        live=[r for r in rows.values()if r['state']in ('running','waiting','issued')]
        cap=plan['width']
        first=next(iter(rows.values()))
        if plan.get('ramp') and first['state']!='done':
            t=first.get('live',{})
            if max(t.get('update',0),t.get('step',0))<plan['ramp']:cap=1
        hold=(dest/'HOLD').exists()or first['state']in ('blocked','failed')
        if not hold and len(live)<cap:
            for name,r in rows.items():
                if r['state']!='pending':continue
                try:
                    if not all(prereq(k)for k in r.get('needs',[])):continue
                    task=PREFIX+name
                    check(not (POOL/(task+'.json')).exists() and not list(BASE.glob('MCP-RL-p04-*/work/p04/'+task+'.issued')),'occupied')
                    r.update(state='issued',at=now());put(status,doc)
                    cmd=['bash','scripts/p04/launch.sh',task,*map(str,r['resources']),r['module'],*r['args']]
                    procs[name]=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,P04_SHA=key,CODEX_HOOK='0'))
                    print(now(),task,flush=True)
                except Exception as exc:r.update(state='blocked',error=repr(exc))
                break
        for p in procs.values():p.poll()
        doc.update(held=hold,at=now(),done=sum(r['state']=='done'for r in rows.values()),
                   issues={k:r.get('error')for k,r in rows.items()if r['state']in ('failed','blocked')})
        put(status,doc)
        if doc['done']+len(doc['issues'])==len(rows)or(first['state']in ('failed','blocked')and not live):
            put(status,dict(doc,finished=now()));return
        time.sleep(7)
if __name__=='__main__':main(sys.argv[1])
