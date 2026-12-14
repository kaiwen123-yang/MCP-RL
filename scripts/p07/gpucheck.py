"""Bounded supervisor for P07 high-memory extension. No new scientific identities here."""
from p07.common import *
from p06 import watch as old
import time,fcntl,collections,shutil
S={'extra':revision(),'wide':'6d58773897499a76cb6f2af439ed3717260394b8',
   'menu':'3e2958d41b6972dcfe92edb43b354e9a6f428ebb',
   'rank':'3e2958d41b6972dcfe92edb43b354e9a6f428ebb'}
D=W/'P07-throughput'
def paths(k):
    r=BASE/('MCP-RL-p04-'+S[k][:12])
    return r,r/'work/p04'/('S7-'+k),POOL.parent/('p07-'+('extension' if k=='extra' else k)+'.lock'),'p07-'+k
def observe(k):
    r,d,lock,name=paths(k)
    s=read(d/'status.json')
    check(s['source']==S[k] and s['plan']==sha(d/'plan.json'),'changed registration')
    issues=dict(s['issues']);active={};cnt=collections.Counter();alive=old.live(name)
    for key,row in s['rows'].items():
        t=row['state'];cnt[t]+=1
        tag=PREFIX+key
        f=POOL/(tag+'.json');out=r/'work/p04'/tag
        if t in ('blocked','failed','not_needed','standby'):continue
        if t=='pending':
            if f.exists() and not alive:issues[tag]='unbound lease'
            continue
        if not f.exists():
            if not alive:issues[tag]='missing lease after dispatch'
            continue
        j=read(f)
        if Path(j['runtime'])!=r or not (out.with_suffix('.issued')).is_file() or out.with_suffix('.issued').read_text().strip()!=S[k]:
            issues[tag]='source or issue mismatch';continue
        if j['state']=='ended':
            if j['exit_code']!=0:issues[tag]='failure'
            if t=='done' and (not(out/'receipt.json').exists() or row.get('receipt')!=sha(out/'receipt.json')):
                issues[tag]='missing or changed worker receipt'
            continue
        pid=j.get('pid') if j['state']=='running' else j.get('owner_pid')
        if not Path('/proc',str(pid)).exists():issues[tag]='nonterminal without owner'
        info={'state':j['state'],'pid':pid}
        if (out/'live.json').exists():
            z=read(out/'live.json')
            for n in ('step','at','phase','optimizer_steps','loss','grad_norm','block_deltas','elapsed_s','reserved','allocated','samples_s'):
                if n in z:info[n]=z[n]
            if k!='menu' and z.get('step',0)>0:
                if z.get('optimizer_steps')!=z['step'] or min(z.get('block_deltas',[0]))<=0:issues[tag]='missing parameter witness'
        active[tag]=info
    return dict(alive=alive,held=(d/'HOLD').exists()or (r/'work/p04/S7-HOLD').exists(),
                finished=s.get('finished'),counts=dict(cnt),active=active,issues=issues)

def revive(k):
    r,d,lock,name=paths(k)
    z=observe(k)
    if z['issues'] or z['alive'] or z['held'] or z['finished'] or not old.free_lock(lock) or not old.clean(r):return False
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=r,text=True).strip()!=S[k]:return False
    module={'wide':'p07.boost','extra':'p07.extension'}.get(k,'p07.menuqueue '+k)
    cmd='export CODEX_HOOK=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/scripts:$PYTHONPATH"; exec work/envs/d57/bin/python -B -u -m '+module+' >>work/p04/S7-'+k+'.log 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',name,'-c',str(r),cmd],check=True)
    return True

def collect():
    sensor=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,utilization.memory,power.draw','--format=csv,noheader,nounits'],text=True)
    used,free,total,busy,mem,power=map(float,sensor.split(','))
    queues={k:observe(k)for k in S}
    return dict(at=now(),queues=queues,deadline=None,free_gib=round(shutil.disk_usage(BASE).free/2**30,1),
        device=dict(used_mib=used,free_mib=free,total_mib=total,compute_active_pct=busy,memory_active_pct=mem,watts=power))

def main():
    check(os.getenv('TMUX') and os.getenv('CODEX_HOOK')=='0'and ROOT.name=='MCP-RL-p04-'+revision()[:12],'scope')
    D.mkdir(exist_ok=True)
    lock=(POOL.parent/'p07-gpu-check.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=D/'state.json';state=read(path) if path.exists() else dict(start=now(),missing={},restarts={},peak_mib=0)
    while not (D/'STOP').exists()and not state.get('finished'):
        try:
            z=collect();qs=z['queues']
            state['peak_mib']=max(state['peak_mib'],z['device']['used_mib'])
            for k,r in qs.items():
                missing=not(r['alive']or r['held']or r['finished']or r['issues'])
                state['missing'][k]=state['missing'].get(k,0)+1 if missing else 0
                if not (D/'HOLD').exists()and state['missing'][k]>=2 and state['restarts'].get(k,0)<2 and z['free_gib']>=100:
                    if revive(k):state['restarts'][k]=state['restarts'].get(k,0)+1
            if all(x['finished']for x in qs.values()):state['finished']=z['at']
            put(D/'latest.json',z);put(path,state)
            with (D/'history.jsonl').open('a')as f:f.write(json.dumps(z,allow_nan=False)+'\n')
            print(z['at'],z['device'],[r['counts']for r in qs.values()],flush=True)
        except Exception:print(now(),traceback.format_exc(),flush=True)
        if not state.get('finished'):time.sleep(90)
if __name__=='__main__':
    if sys.argv[1:]==['check']:print(json.dumps(collect()))
    else:main()
