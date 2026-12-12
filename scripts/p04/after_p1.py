"""Two finite P1 consumers, not a periodic service. One lease per analysis."""
from pathlib import Path
import subprocess as sp,os,fcntl,time
from p02x.resident import ROOT,POOL,put,read,FLAGS,head
from p02x.ladder import sha
def run():
    rev=head()
    assert ROOT.name.endswith(rev[:12]) and os.environ.get('CODEX_HOOK')=='0' and os.getenv('TMUX')
    d=ROOT/'work/p04/p1-consumers'
    d.mkdir(exist_ok=True)
    lock=(d/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    models={'P04-dev-force-negative':('p04.force_negative',4),'P04-dev-B11':('p04.material_shear',3)}
    pool=POOL/'jobs'
    def poll():
        counts={}
        for i in range(8):
            f=pool/f'P04-dev-P1-{i:02d}.json'
            t=read(f)
            assert t['runtime'].endswith('MCP-RL-p04-e6b0bda33554')
            if t['state']=='ended':
                assert t['exit_code']==0 and (Path(t['runtime'])/f'work/p04/P1/parent-{i:02d}/result.json').exists()
                counts[t['job']]=sha(f)
            else:assert Path('/proc',str(t['owner_pid'])).is_dir()
        return counts
    state=dict(revision=rev,jobs={},**FLAGS)
    def mark():put(d/'status.json',state)
    while True:
        state.update(receipts=poll())
        mark()
        if len(state['receipts'])==8:break
        time.sleep(12)
    processes={}
    for k,(name,ram) in models.items():
        f=pool/(k+'.json')
        if not f.exists():
            assert not (d.parent/(k+'.issued')).exists()
            processes[k]=sp.Popen(['bash','scripts/p04/launch.sh',k,'1',str(ram),'0','1',name],
                                   env=dict(os.environ,P04_SHA=rev))
            print(k,processes[k].pid,flush=True)
    for k,p in processes.items():p.wait()
    for k,(name,ram) in models.items():
        f=pool/(k+'.json')
        t=read(f)
        assert t['runtime']==str(ROOT) and t['command'][1:]==['-B','-u','-m',name]
        rec=d.parent/k/'summary.json'
        state['jobs'][k]=dict(lease_sha=sha(f),exit_code=t.get('exit_code'),receipt=sha(rec) if rec.exists() else None)
    state.update(complete=all(not v['exit_code'] and v['receipt'] for v in state['jobs'].values()))
    mark()
if __name__=='__main__':run()
