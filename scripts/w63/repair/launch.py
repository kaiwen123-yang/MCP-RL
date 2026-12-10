"""Issue only the finite new B1 subset and use D57's existing atomic paired leases."""
from w63.next.registry import ROOT,OUT,read,sha,now
from w63.next.admit import RUN as PRIOR
from w63.repair.register import ADMISSION
from pathlib import Path
import os,subprocess as sp,fcntl
POOL=ROOT.parent/'MCP-RL-w61-joint/work/w61/pool/jobs'
JOBS=ROOT/'work/w63/jobs'
def dispatch():
    source=sp.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    tag=read(ADMISSION)
    assert tag['previous']=={'new':14,'prior':10,'held':50}
    assert len(list(PRIOR.glob('next-*/*-issued.json')))==8
    assert len(list((ROOT.parent/'MCP-RL-w63-next-runtime/work/w63/jobs').glob('next-*/dispatch.json')))==6
    assert sum(2*len(x['modes']) for x in tag['authorized'].values())+8<=20
    assert ADMISSION.read_bytes()==sp.check_output(['git','show','HEAD:'+str(ADMISSION.relative_to(ROOT))],cwd=ROOT)
    with (JOBS.parent/'repair-admission.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        for parent,entry in tag['authorized'].items():
            job=entry['name'];dest=JOBS/job
            session='w63-repair-'+parent.removeprefix('rv3-value-')
            if (POOL/('w63-'+job+'.json')).exists() or (dest/'acquisition.json').exists() or (dest/'receipt.json').exists() or list(dest.glob('*-issued.json')):continue
            if sp.run(['tmux','has-session','-t','='+session],stderr=sp.DEVNULL).returncode==0:continue
            dest.mkdir(exist_ok=True,parents=True)
            sp.run(['tmux','new-session','-d','-s',session,'-c',str(ROOT),'bash','scripts/w63/repair/paired.sh',parent,job,source],check=True)
            print(now(),session,entry['modes'],flush=True)
if __name__=='__main__':dispatch()
