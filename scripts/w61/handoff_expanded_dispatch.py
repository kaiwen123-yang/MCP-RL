"""Transfer native submission authority without interrupting the prior pool's physical workers."""
import fcntl,json,os,signal,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'work/w61/learning/W61-E-M1-hybrid-v1/e61-hybrid-m1-01'
WORK=RUN/'parallel-final'
POOL=ROOT.parent/'MCP-RL-w61-joint/work/w61/pool'
OUT=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/learning/e61-hybrid-m1-01/final-evaluation'
read=lambda p:json.loads(p.read_bytes())
def save(p,obj):
    tmp=p.with_name(p.name+'.pending');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(p)
def ident(pid):
    p=Path('/proc')/str(pid)
    try:return dict(pid=pid,argv=[v.decode() for v in (p/'cmdline').read_bytes().split(b'\0') if v],cwd=str((p/'cwd').resolve()),
                    ticks=(p/'stat').read_text().split(') ',1)[1].split()[19],sid=os.getsid(pid))
    except (FileNotFoundError,ProcessLookupError):return None
def children(pid):
    kids=set()
    for f in (Path('/proc')/str(pid)/'task').glob('*/children'):
        try:kids.update(int(c) for c in f.read_text().split())
        except FileNotFoundError:pass
    return kids
def owns_file(pid,path):
    return any(os.path.realpath(fd)==str(path) for fd in (Path('/proc')/str(pid)/'fd').glob('*'))
def main():
    hand=WORK/'expanded-owner-transition.json'
    if hand.exists() and read(hand).get('new_owner_confirmed'):return
    old=read(WORK/'live.json')['pid'];p=Path('/proc')/str(old);who=ident(old)
    if not who or who['cwd']!=str(ROOT) or who['argv']!=['python','-u','scripts/w61/final_dispatch.py','--after-current']:
        raise ValueError('Frozen dispatch owner has changed')
    caught=int(next(s.split()[1] for s in (p/'status').read_text().splitlines() if s.startswith('SigCgt:')),16)
    if not caught&(1<<(signal.SIGINT-1)) or not owns_file(old,RUN/'final-evaluator.lock'):raise ValueError('Unexpected evaluator authority or interrupt disposition')
    before={}
    receipt=dict(previous=who,policy='Signal only the idle Python admission loop. Its context managers release global submission authority and join all already-running lease futures in the original terminal.')
    save(hand,receipt)
    command=f'cd {ROOT} && source scripts/autodl_d57_env.sh && export PYTHONPATH="{ROOT}/scripts:{ROOT}/scripts/w61:$PYTHONPATH" && exec python -u scripts/w61/final_dispatch.py --after-current >> {WORK}/dispatcher-expanded.log 2>&1'
    new=int(subprocess.check_output(['tmux','new-window','-dP','-F','#{pane_pid}','-t','w61-e-parallel-final','-n','expanded-physics',command],text=True))
    while not owns_file(new,RUN/'final-evaluator.lock'):
        if ident(new) is None:raise RuntimeError('Successor exited before waiting on the prior native authority')
        time.sleep(.1)
    while True:
        active=[read(f) for f in (POOL/'jobs').glob('w61-e-final-*.json')]
        children_before={j['owner_pid'] for j in active if j['state'] in ('waiting','running')}
        if ((p/'wchan').read_text().strip()=='hrtimer_nanosleep'
            and children(old)<=children_before
            and not read(WORK/'live.json')['all_cases'].get('publication_pending',0)):break
        time.sleep(.25)
    for j in active:
        if j['state'] in ('running','waiting'):
            before[j['job']]=dict(owner=ident(j['owner_pid']),child=ident(j['pid']) if j.get('pid') else None,slots=j.get('slots'))
    if ident(old)!=who or not owns_file(old,RUN/'final-evaluator.lock'):raise RuntimeError('Prior admission identity changed at handoff')
    receipt.update(successor_pid=new,inherited=before,signalled_unix=time.time())
    save(hand,receipt)
    os.kill(old,signal.SIGINT)
    while True:
        if ident(new) is None:raise RuntimeError('New dispatcher exited during handoff')
        live=read(WORK/'live.json')
        if live['pid']==new and live['single_dispatch_owner']:break
        time.sleep(.2)
    after={}
    for n,v in before.items():
        j=read(POOL/'jobs'/(n+'.json'))
        state=j['state'];cur=ident(j['owner_pid']);kid=ident(j['pid']) if j.get('pid') else None
        if state in ('running','waiting'):
            if v['owner'] and cur!=v['owner']:raise ValueError('Inherited native lease owner changed: '+n)
            if v['child'] and kid!=v['child']:raise ValueError('Inherited native physical worker changed: '+n)
        after[n]=dict(state=state,slots=j.get('slots'),owner_pid=j['owner_pid'],child_pid=j.get('pid'))
    receipt.update(new_owner_confirmed=True,observed_unix=time.time(),new=ident(new),after=after,old_waits_for_its_children=ident(old) is not None,
        reported_capacity=live['capacity'])
    save(hand,receipt);save(OUT/'expanded-dispatch-handoff.json',receipt)
    print(new,live['capacity'],'inherited',len(before),'without changing physical worker identities',flush=True)
if __name__=='__main__':main()
