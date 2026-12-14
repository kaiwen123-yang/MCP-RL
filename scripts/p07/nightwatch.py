"""D57 checks while PC is offline. Only missing, previously registered managers may be restored."""
from p07.common import *
from p07 import pulse
from p06 import watch as old
from collections import Counter
import time,fcntl,shutil
MAIN='009a9a285317f81b3a121be0d07f3ca17a27a3a1'
NREV='7ee742344082023f290fb9b3426e87810dff66ee'
XREV='2cf62c9ff9ccbd0d32032b316086733fbd8ded05'
DIR=W/'P07-overnight'
def tree(sha1):
    return BASE/('MCP-RL-p04-'+sha1[:12])
def params(tag):
    root=tree({'night':NREV,'P7X':XREV,'core':MAIN}[tag])
    d=root/'work/p04'
    if tag=='night':
        return root,d/'S7-night',POOL.parent/'p07-night.lock','p07-night','p07.night','S7-night'
    if tag=='P7X':
        return root,d/'P7X-queue',d/'P7X-queue/owner.lock','p07p-x','p07p.external_queue','P7X-queue'
    return root,d/'P07-run',POOL.parent/'P07-manager.lock','p07-watch','p07.pulse run','S7-watch'

def observation(tag):
    r,d,lock,session,cmd,log=params(tag)
    active=old.live(session)
    if tag=='core':
        meta=read(d/'state.json');v=read(d/'latest.json')
        return dict(finished=bool(meta.get('finished')),held=(d/'HOLD').exists(),alive=active,
             last=v['at'],cpu=v.get('cpu'),gpu=v['gpu'],queues={k:z['states']for k,z in v['queues'].items()},
             issues={k:z['errors'] for k,z in v['queues'].items() if z['errors']},report_exit=meta.get('report_exit'))
    s=read(d/'status.json')
    check(s['plan']==sha(d/'plan.json') and r.name.endswith(s['source'][:12])and
          s['source']==(NREV if tag=='night'else XREV),'queue registry')
    bad=dict(s.get('issues',s.get('errors',{})));live={};cnt=Counter()
    for k,row in s['rows'].items():
        state=row.get('stage',row.get('state'));cnt[state]+=1
        if state in ('done','blocked','failed','reconcile','not_needed'):continue
        job=k if tag=='P7X'else PREFIX+k
        f=POOL/(job+'.json')
        issue=r/'work/p04'/(job+'.issued')
        if state in ('standby','pending'):
            if f.exists()or issue.exists():bad[job]='unexpected issue'
            continue
        if not f.exists() or not issue.exists():
            if not active:bad[job]='incomplete dispatch'
            continue
        t=read(f)
        if t.get('runtime')!=str(r) or issue.read_text().strip()!=s['source']:
            bad[job]='identity disagreement';continue
        if t['state']=='ended':continue
        pid=t.get('pid') if t['state']=='running'else t.get('owner_pid')
        if not pid or not (Path('/proc')/str(pid)).is_dir():bad[job]='owner absent'
        rec=dict(state=t['state'],pid=pid)
        for file in ('live.json','status.json'):
            path=r/'work/p04'/job/file
            if not path.exists():continue
            row=read(path)
            rec.update({i:row[i]for i in ('update','optimizer_steps','actor_delta','steps','active','phase','at','elapsed_s')if i in row})
            if 'rows'in row:rec['branches']=len(row['rows'])
        live[job]=rec
    return dict(alive=active,finished=bool(s.get('finished')),held=s.get('held',False)or(d/'HOLD').is_file(),
             phase=s.get('phase'),states=dict(cnt),issues=bad,active=live,plan=s['plan'],
             cohorts=s.get('activated',s.get('admission',[])))

def revive(k):
    if k=='delivery':return old.revive('delivery')
    r,d,lock,name,mod,log=params(k)
    v=observation(k)
    if v['alive'] or v['held'] or v['finished'] or (d/'STOP').exists():return False
    if k!='core' and v['issues']:return False
    if not old.free_lock(lock)or not old.clean(r):return False
    expected={'night':NREV,'core':MAIN,'P7X':XREV}[k]
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=r,text=True).strip()!=expected:return False
    env='export CODEX_HOOK=0 PYTHONDONTWRITEBYTECODE=1 P04_SHA='+expected+' PYTHONPATH="$PWD/scripts:$PYTHONPATH"; '
    cmd=env+'exec work/envs/d57/bin/python -B -u -m '+mod+' >>work/p04/'+log+'.log 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',name,'-c',str(r),cmd],check=True)
    return True

def ledger():
    signed=[];pending=[];invalid=[];ongoing=[]
    for p in list(POOL.glob('P04-dev-?7-*.json'))+list(POOL.glob('P04-dev-P7X-*.json')):
        j=read(p)
        if j['state']!='ended':ongoing.append(p.stem);continue
        if j['exit_code']!=0:invalid.append(p.stem);continue
        f=pulse.D/'complete'/p.name
        if not f.exists():pending.append(p.stem);continue
        a=read(f)
        if a['ticket_sha256']!=sha(p) or not a['assets'] or not all(
            r['state']=='uploaded' and r['size']>0 and len(r['sha256'])==64 for r in a['assets']):
            pending.append(p.stem);continue
        signed.append(p.stem)
    return dict(verified=len(signed),pending=pending,invalid=invalid,active=ongoing)

def scan():
    return dict(at=now(),free_gib=round(shutil.disk_usage(BASE).free/2**30,2),delivery=old.live('p04-delivery'),
                queues={k:observation(k)for k in ('core','night','P7X')},ledger=ledger(),
                gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,power.draw','--format=csv,noheader'],text=True).strip())

def main():
    check(os.environ.get('TMUX')and os.environ.get('CODEX_HOOK')=='0'and ROOT.name=='MCP-RL-p04-'+revision()[:12],'scope')
    lock=(POOL.parent/'p07-overnight.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    DIR.mkdir(exist_ok=True)
    f=DIR/'state.json'
    s=read(f) if f.exists()else dict(started=now(),source=revision(),missing={},restored={},report=None,deadline=None)
    while not s.get('finished') and not (DIR/'STOP').exists():
        try:
            v=scan()
            due=[k for k,r in v['queues'].items() if not (r['alive']or r['finished']or r['held'])]
            if not v['delivery'] and v['queues']['core']['finished'] and not (pulse.D/'finish').exists():due.append('delivery')
            if not (DIR/'HOLD').exists()and v['free_gib']>90:
                for k in ('core','night','P7X','delivery'):
                    s['missing'][k]=1+s['missing'].get(k,0) if k in due else 0
                    if s['missing'][k]>=2 and s['restored'].get(k,0)<2 and revive(k):
                        s['restored'][k]=s['restored'].get(k,0)+1
            # The clock is only a sampling clock. Health continues through release acknowledgements.
            h=v['at'][:13]
            if s.get('last_hour')!=h:
                with (DIR/'hourly.jsonl').open('a') as stream:stream.write(json.dumps(v,sort_keys=True)+'\n')
                s['last_hour']=h
            if all(w['finished']for w in v['queues'].values()) and not v['ledger']['active']and not v['ledger']['pending']:
                s['finished']=v['at']
            put(DIR/'latest.json',v);put(f,s)
            print(v['at'],v['gpu'],v['ledger']['verified'],len(v['ledger']['pending']),due,flush=True)
        except Exception:
            print(now(),traceback.format_exc(),flush=True)
        if not s.get('finished'):time.sleep(90)
if __name__=='__main__':
    if sys.argv[1:]==['check']:print(json.dumps(scan()))
    else:main()
