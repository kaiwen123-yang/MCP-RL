"""Watch G's selection from a separate tmux window. Only the waveform route changes owners."""
import fcntl,time
from . import g,h
from .common import *
from .s6_review import decision
from p09.controller import exclusive

def preview():
    # The selection ticket is only issued after the three reports and all 48 controls are signed.
    docs=[]
    for stage in ('s','c1','clock'):
        path,j=verified_job(g.report(stage))
        check(path==h.GW/g.report(stage) and j['source']==h.GREV and
              j['report_sha']==sha(path/'report.json'),'selection input')
        docs.append(read(path/'report.json'))
    return decision(*docs)

def claim(rev):
    if not preview()['main']:return False
    check(not any((h.GD/'intents'/(k+'.json')).exists()for k in h.REST),'G follow-ups already submitted')
    path=h.GD/'HOLD'
    if not path.exists():exclusive(path,h.mark(rev))
    check(read(path)==h.mark(rev),'different hold')
    return True

def handover(rev):
    b=read(h.GD/'boundary.json')
    check(b['source']==h.GREV and b['registry']==h.STAMP and sha(g.REG)==h.STAMP,'source batches')
    check(os.environ['P14_LANE']=='h' and os.environ.get('TMUX') and os.environ['CUDA_VISIBLE_DEVICES']=='','tmux')
    intent=h.GD/'intents'/(g.GATE+'.json')
    log=h.D/'handover.json'
    print(now(),'watching',g.GATE,rev,flush=True)
    put(log,dict(at=now(),phase='waiting_for_G_selection',source=h.GREV,successor=rev))
    while not intent.is_file():
        if (h.GD/'complete.json').is_file():
            put(log,dict(at=now(),phase='G_closed_without_selection',source=h.GREV))
            return
        time.sleep(1)
    if not claim(rev):
        put(log,dict(at=now(),phase='G_retains_ownership',source=h.GREV))
        print(now(),'no waveform experiment; G keeps the original selection and summary',flush=True)
        return
    put(log,dict(at=now(),phase='waiting_for_G_receipt',source=h.GREV,successor=rev))
    while True:
        state=read(h.GD/'status.json')
        t=state['tasks'][g.GATE]
        if t['stage']=='done' and t.get('assets'):break
        check(t['stage'] not in ('error','blocked'),'G selection failed')
        time.sleep(5)
    doc,records=h.upstream(rev)
    check(doc==preview(),'selection changed')
    put(log,dict(at=now(),phase='H_owns_remaining_trials',source=h.GREV,successor=rev,
                 retained=len(records),decision=sha(h.GW/g.GATE/'decision.json')))
    start="source scripts/p14/env.sh; export CUDA_VISIBLE_DEVICES='' P14_LANE=h P14_CPU_WORKERS=15; exec "
    for name,line in [('h-storage','python -B -u -m p14.queue storage'),('h-collection','nice -n 15 python -B -u -m p14.s6_publication')]:
        subprocess.run(['tmux','new-window','-d','-t','p14-g:','-n',name,'-c',str(ROOT),
            start+line+' >> work/p04/P14H/'+name+'.log 2>&1'],check=True)
    print(now(),'signed ownership move',rev,flush=True)
    os.execv(sys.executable,[sys.executable,'-B','-u','-m','p14.queue'])

def main():
    rev=frozen()
    h.load()
    with (h.D/'handover.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        handover(rev)
if __name__=='__main__':main()
