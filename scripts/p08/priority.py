"""P08 first-cohort priority. Consume two owned HOLD markers once; no job control."""
from pathlib import Path
import datetime,fcntl,hashlib,json,os,signal,stat,subprocess,sys,time
B=Path('/root/autodl-tmp')
D=B/'P08-priority-20261215'
OWNER=b'P08-accel-20261215-v1\n'
# Only this session's original, exclusive-create markers can be consumed.
INODES={'gpu':31404529699,'rigid':22608384999}
ARM=('coupled','peak','swap','band')
INITIAL=['P04-dev-P8-'+x for a in ARM for x in (f'fit-{a}-8011',f'e-{a}-8011-now')]
def read(p):return json.loads(p.read_bytes())
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def emit(**payload):
    record=dict(at=now(),**payload)
    print(json.dumps(record),flush=True)
    t=D/'latest.tmp';t.write_text(json.dumps(record));t.replace(D/'latest.json')
def q(k):
    prefix='569d3f8ca149' if k=='rigid' else 'cb4921852235'
    return B/('MCP-RL-p04-'+prefix)/'work/p04'/('P08-'+k)
def owned(k):
    f=q(k)/'HOLD'
    try:z=f.lstat()
    except FileNotFoundError:return False
    return (stat.S_ISREG(z.st_mode) and z.st_nlink==1 and z.st_ino==INODES[k]
            and f.resolve()==f and f.read_bytes()==OWNER)
def release(k,why):
    if owned(k):
        (q(k)/'HOLD').unlink()
        emit(released=k,reason=why)
def verified(k,reg):
    path=q(k);s=read(path/'status.json');p=path/'plan.json'
    if not (s['source']==reg[k]['source'] and s['registry']==reg[k]['registry']==hashlib.sha256(p.read_bytes()).hexdigest()
            and path.parents[2].name=='MCP-RL-p04-'+s['source'][:12]
            and len(s['tasks'])==reg[k]['jobs'] and read(p)['line']==k):
        raise ValueError('plan or status mismatch '+k)
    return s
def decide(l,g,r,managers):
    if any(s.get('issues') for s in (l,g,r)) or not managers:
        return ('gpu','rigid'),'technical exception or manager absent'
    if l.get('held') or l.get('finished'):
        return ('gpu','rigid'),'primary no longer competing'
    if g.get('compute_finished') or g.get('finished'):
        return ('gpu','rigid'),'all probe work computed'
    if all(l['tasks'][name]['stage']=='done' for name in INITIAL):
        return ('gpu',),'four 8011 weights and primary evaluations accepted'
    return (), 'first weights and now panels'
def stop(*_):raise SystemExit
def main():
    if not (os.getenv('TMUX') and os.environ.get('CODEX_HOOK')=='0' and Path.cwd()==D and D.resolve()==D):
        raise RuntimeError('tmux operator only')
    lock=(D/'owner.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT):signal.signal(sig,stop)
    try:
        reg=read(D/'runtime.json')
        while any(owned(k)for k in INODES):
            l,g,r=[verified(k,reg)for k in ('learn','gpu','rigid')]
            sessions=set(subprocess.check_output(['tmux','list-sessions','-F','#{session_name}'],text=True).splitlines())
            ok=all('p08-'+k in sessions or s.get('finished')for k,s in [('learn',l),('gpu',g),('rigid',r)])
            lines,why=decide(l,g,r,ok)
            for k in lines:release(k,why)
            left=[k for k in INODES if owned(k)]
            emit(held_by_this_process=left,reason=why,primary_done=sum(l['tasks'][n]['stage']=='done' for n in INITIAL),
                 learn=l['counts'],gpu=g['counts'],rigid=r['counts'])
            if not left:break
            time.sleep(20)
    finally:
        for k in INODES:release(k,'restore on exit')
if __name__=='__main__':main()
