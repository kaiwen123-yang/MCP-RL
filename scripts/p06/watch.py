"""D57-only supervisor. No Codex process, credential handling or arbitrary commands.
Can relaunch only a missing, previously verified queue owner or delivery writer.
Never kill a process or retry an issued scientific job.
"""
from p06.common import *
import fcntl,time,shutil,collections
LINES={'gait':'be0690138246','panel':'1a7147be34cc','fusion':'e2ed9bb7033f','readout':'9f1fed2e257d',
       'visits':'a4314268fb19','ground':'f3a869b494a0','night':'e2492889a69a','joint-rest':'3612c374f0e4'}
RELEASE=BASE/'P04-release-20261212-d57'
LOG=W/'night-health'
def tree(head):return BASE/('MCP-RL-p04-'+head)
def live(name):
    return subprocess.run(['tmux','has-session','-t','='+name],capture_output=True).returncode==0
def free_lock(file):
    if not file.is_file():return False
    with file.open('rb') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        return True
def paths(name):
    check(name in LINES or name=='delivery','unknown process')
    if name=='delivery':
        return tree('23bd65f0fc12'),RELEASE,RELEASE/'writer.lock','p04-delivery'
    r=tree(LINES[name]);d=r/'work/p04'
    if name=='joint-rest':return r,d/'j6-rest',POOL.parent/'p06j-rest.lock','p06-joint-rest'
    folder=d/('S6-'+name)
    return r,folder,folder/'runner.lock','p06-'+name
def clean(r):
    return (subprocess.check_output(['git','rev-parse','HEAD'],cwd=r,text=True).strip()[:12]==r.name[-12:]
            and not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=r))
def revive(name):
    r,d,lock,session=paths(name)
    if live(session) or not free_lock(lock) or (d/'HOLD').exists()or (LOG/'HOLD').exists():return False
    check(clean(r),'unrecognized tree '+str(r))
    prefix='export CODEX_HOOK=0 PYTHONDONTWRITEBYTECODE=1; '
    env='export PYTHONPATH="$PWD/scripts:$PYTHONPATH"; '
    if name=='delivery':
        if (d/'finish').exists()or(d/('retire-'+r.name)).exists():return False
        cmd=prefix+'source scripts/autodl_d57_env.sh; '+env+'python -B -u -m p04.delivery >>work/p04/release.log 2>&1'
    elif name=='joint-rest':
        cmd=prefix+'source scripts/autodl_d57_env.sh; '+env+'export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; python -B -u -m p06j.queue >>work/p04/j6-rest.log 2>&1'
    else:
        cmd=prefix+env+f'work/envs/d57/bin/python -B -u -m p06.queue {name} >>work/p04/S6-{name}.log 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(r),cmd],check=True)
    return True
def inventory():
    jobs={};flags={}
    for f in POOL.glob('P04-dev-[SJ]6-*.json'):
        v=read(f);key=f.stem
        if v['state']=='ended':
            if v.get('exit_code')!=0:flags[key]='nonzero exit; manual reconciliation'
            continue
        pid=v.get('pid')if v['state']=='running'else v.get('owner_pid')
        try:alive=bool(pid and (Path('/proc')/str(pid)/'cwd').resolve()==Path(v['runtime']).resolve())
        except OSError:alive=False
        if not alive:flags[key]='missing live owner; no reissue'
        d=Path(v['runtime'])/'work/p04'/key
        x=dict(pid=pid,state=v['state'],alive=alive)
        if(d/'live.json').is_file():
            t=read(d/'live.json')
            x.update({k:t[k] for k in ('step','update','phase','at','last_update_s','samples_s','elapsed_s')if k in t})
        if(d/'status.json').is_file():
            t=read(d/'status.json');x.update(branch=t.get('active'),count=len(t.get('rows',{})))
        jobs[key]=x
    return jobs,flags
def step(memory,enable):
    jobs,issues=inventory()
    out=dict(at=now(),active=jobs,issues=issues,queues={},restarts=[],free_gib=round(shutil.disk_usage(BASE).free/2**30,1))
    try:out['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu,power.draw','--format=csv,noheader'],text=True).strip()
    except Exception:issues['GPU']='read failure'
    report=read(RELEASE/'delivery.json')
    out['delivery']=dict(at=report.get('at'),issues=report.get('issues'),verified=report.get('verified'))
    wanted=[]
    for name in LINES:
        root,d,lock,session=paths(name)
        path=d/'status.json'
        if not path.is_file():
            issues[name]='missing prior status; no automatic creation'
            continue
        v=read(path)
        check(v['source'][:12]==LINES[name],'wrong queue source')
        states=collections.Counter(r['state']for r in v['rows'].values())
        running=live(session);held=bool((d/'HOLD').exists() or (LOG/'HOLD').exists())
        out['queues'][name]=dict(states=states,live=running,held=held,finished=v.get('finished'),issues=v.get('issues'))
        if v.get('issues'):issues[name]=v['issues']
        if v.get('finished') or held:continue
        if not running:
            # Never relaunch during a partially issued transaction without a recognized W61 record.
            incomplete=[r.get('id',k) for k,r in v['rows'].items() if r['state']in ('issued','submitted')
                        and not (POOL/((k if name=='joint-rest' else PREFIX+k)+'.json')).exists()]
            if incomplete:issues[name]='unbound issues: '+str(incomplete)
            elif free_lock(lock) and not v.get('issues'):wanted.append(name)
    if report.get('issues'):issues['delivery']=report['issues']
    if out['free_gib']<90:issues['space']='below 90 GiB; no auto-deletion'
    if not live('p04-delivery') and not (RELEASE/'finish').exists():wanted.append('delivery')
    for name in (*LINES,'delivery'):
        rec=memory.setdefault(name,dict(missing=0,attempts=0))
        rec['missing']=rec['missing']+1 if name in wanted else 0
        if rec['missing']<2:continue
        if rec['attempts']>=2:issues[name]='owner restart budget exhausted';continue
        if enable and out['free_gib']>90 and not (LOG/'HOLD').exists():
            if revive(name):
                rec.update(missing=0,attempts=rec['attempts']+1)
                out['restarts'].append(name)
    out['recovery_state']=memory
    out['settled']=bool(len(out['queues'])==len(LINES)and all(x['finished']for x in out['queues'].values())
                       and not jobs and not report['active'] and not issues)
    return out
def monitor():
    check(ROOT.name=='MCP-RL-p04-'+revision()[:12]and os.environ.get('TMUX') and os.environ.get('CODEX_HOOK')=='0','scope')
    LOG.mkdir(exist_ok=True)
    guard=(LOG/'watch.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    mem=read(LOG/'state.json')if (LOG/'state.json').exists()else {}
    while not (LOG/'STOP').exists():
        try:
            info=step(mem,True)
            put(LOG/'state.json',mem)
            put(LOG/'latest.json',info)
            with (LOG/'history.jsonl').open('a')as f:f.write(json.dumps(info,ensure_ascii=False)+'\n')
            print(now(),len(info['active']),info['restarts'],info['issues'],flush=True)
            if info['settled']:return
        except Exception:
            print(now(),traceback.format_exc(),flush=True)
        time.sleep(120)
if __name__=='__main__':
    print(json.dumps(step({},False),ensure_ascii=False))
