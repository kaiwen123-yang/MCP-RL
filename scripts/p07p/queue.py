"""P07P persistent owner. Never reissue existing identities or rerun old physical work."""
import os,fcntl,time,sys,subprocess as sp,shutil,hashlib,traceback
from pathlib import Path
from p02x.resident import read,put,head,FLAGS,ROOT,POOL
REV=head();HERE=ROOT/'work/p04';STATE=HERE/'P7-queue';JOBS=POOL/'jobs'
PILOT='8a1d227f0e49ef46e8005b9bd47203f3499f847a'
def chk(ok,s):
    if not ok:raise RuntimeError(s)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(i):return f'P04-dev-P7-h-{i:03d}'
def update(b):return f'P04-dev-P7-update-{b:02d}'
def assignment():
    items={}
    for b in range(6):
        ck='init' if b==0 else str(HERE/update(b-1)/'result.json')
        for i in range(8*b,8*b+8):
            items[key(i)]=dict(batch=b,kind='native',args=['p07p.run',str(i),ck],stage='pending' if i else 'pilot')
        items[update(b)]=dict(batch=b,kind='update' if b<4 else 'evaluation',args=['p07p.learn',str(b)],stage='pending')
    return items
def observe(k,r,child):
    path=JOBS/(k+'.json')
    rev=PILOT if k==key(0) else REV
    root=ROOT.parent/('MCP-RL-p04-'+rev[:12])
    dd=root/'work/p04';f=dd/k
    if not path.is_file():
        if r['stage']=='submitted' and child is not None and child.poll() is None:return
        chk(r['stage']=='pending' and not (dd/(k+'.issued')).exists(),'absent W61 ticket, inspect launch')
        return
    t=read(path)
    chk(t['job']==k and t['runtime']==str(root) and (dd/(k+'.issued')).read_text().strip()==rev
        and t['command'][1:]==['-B','-u','-m',*r['args']],'ticket mismatch')
    r.update(stage=t['state'],pid=t.get('pid'),started=t.get('started'))
    if t['state']!='ended':
        chk(Path('/proc',str(t['owner_pid'])).exists(),'lease owner disappeared')
        if (f/'status.json').exists():
            v=read(f/'status.json')
            r.update(state=v['status'],branches=len(v.get('rows',{})),active=v.get('active'))
        return
    chk(t['exit_code']==0,'worker exit '+str(t['exit_code']))
    v=read(f/'result.json')
    chk(v['id']==k and v['source']==rev and v['blocked'] is False,'reconcile '+str(v.get('status')))
    if k==key(0):
        chk(v['eligible'] and v['completed_panels']==4 and all(v['paired'][str(n)]['raw_fz'] is not None
          and v['paired'][str(n)]['applied_ctrl'] is not None for n in ('G1','contact')),'pilot coverage')
    r.update(stage='done',state=v['status'],branches=v.get('completed_panels'),paired=v.get('eligible'),
        success=v.get('successes'),active=None,lease_sha=sha(path),receipt_sha=sha(f/'result.json'),
        samples=v.get('n'),accepted_steps=v.get('accepted_steps'),ended=t['ended'])
def main():
    chk(os.environ.get('CODEX_HOOK')=='0' and os.getenv('TMUX') and ROOT.name=='MCP-RL-p04-'+REV[:12]
        and REV==os.environ['P04_SHA'],'frozen tmux')
    STATE.mkdir(exist_ok=True)
    lock=(STATE/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=dict(source=REV,pilot=PILOT,train_parents=32,eval_parents=16,positions=192,lanes=3,resources=[1,4,0,2],
        steps='4 training batches of 8 and 2 fixed evaluation batches',items=assignment(),**FLAGS)
    reg=STATE/'plan.json';status=STATE/'status.json'
    if not reg.is_file():put(reg,plan)
    chk(read(reg)==plan,'registry drift')
    d=read(status) if status.exists() else dict(source=REV,plan=sha(reg),rows=assignment(),**FLAGS)
    chk(d['plan']==sha(reg) and d['source']==REV,'status changed')
    rows=d['rows'];kids={}
    active={'submitted','waiting','running'}
    while True:
        for p in kids.values():p.poll()
        for k,r in rows.items():
            if r['stage'] in ('done','reconcile'):continue
            try:observe(k,r,kids.get(k))
            except Exception as exc:r.update(stage='reconcile',reason=repr(exc))
        issues={k:r['reason'] for k,r in rows.items() if r['stage']=='reconcile'}
        occupied=[k for k,r in rows.items() if r['stage']in active]
        others=[p.stem for p in JOBS.glob('P04-dev-P7-*.json') if p.stem not in rows and read(p)['state']!='ended']
        free=shutil.disk_usage(STATE).free/2**30
        hold=(STATE/'HOLD').exists() or free<90 or bool(others)
        if not issues and not hold and rows[key(0)]['stage']=='done':
            for k,r in rows.items():
                if len(occupied)>=3:break
                if r['stage']!='pending':continue
                b=r['batch']
                if b and rows[update(b-1)]['stage']!='done':break
                if r['kind']!='native' and not all(rows[key(i)]['stage']=='done' for i in range(8*b,8*b+8)):break
                chk(not (JOBS/(k+'.json')).exists() and not (HERE/k).exists() and
                    not list(ROOT.parent.glob('MCP-RL-p04-*/work/p04/'+k+'.issued')),'occupied '+k)
                cmd=['bash','scripts/p04/launch.sh',k,*map(str,plan['resources']),*r['args']]
                r.update(stage='submitted',issued=time.time())
                put(status,d)
                kids[k]=sp.Popen(cmd,cwd=ROOT,env=dict(os.environ,P04_SHA=REV,CODEX_HOOK='0',
                                  CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
                occupied.append(k)
                print(k,kids[k].pid,flush=True)
        d.update(at=time.time(),issues=issues,held=hold,others=others,free_gib=round(free,2),
                 active=occupied,done=sum(r['stage']=='done' for r in rows.values()))
        if not occupied and (issues or d['done']==len(rows)):
            put(status,dict(d,finished=time.time(),outcome='inspect' if issues else 'complete'))
            return
        put(status,d);time.sleep(10)
if __name__=='__main__':main()
