"""P03-dev E05. Check all four 128-update actors without influencing training."""
import os,json,sys,time,subprocess
from pathlib import Path
from p03.evidence import PPO,root,POOL,sha
from p02x.resident import put,head,FLAGS,read

def find(arm):
    base=root(2)/'work/p03/P03-dev-E02'/arm
    p=base/'progress.jsonl'
    if p.is_file():
        with p.open('rb') as f:
            for row in f:
                if not row.endswith(b'\n'):break
                rec=json.loads(row)
                if rec['update']==128:
                    assert rec['source']=='c48eac517843faae1a5ff5eae49c0ab0ec8f8b9e'
                    assert rec['physical_id']==read(base/'start.json')['physical_id']
                    assert sha(base/rec['checkpoint']['name'])==rec['checkpoint']['sha256']
                    return rec
    return None

def queue():
    pending=list(PPO);status={}
    while pending:
        for a in pending.copy():
            lease=POOL/('P03-dev-E02-'+a+'.json')
            key='P03-dev-E05-'+a
            if (POOL/(key+'.json')).exists():
                pending.remove(a);continue
            if find(a):
                code=subprocess.call(['bash','scripts/p03/launch.sh',key,'2','4','11088','1','p03.early',a])
                status[a]=dict(rc=code)
            elif lease.exists() and read(lease)['state']=='ended':
                status[a]=dict(blocked='no update 128')
            elif not lease.exists() and subprocess.call(['tmux','-L','p03dev','has-session','-t','=E02'],stderr=subprocess.DEVNULL):
                status[a]=dict(blocked='predecessor not dispatched')
            else:continue
            pending.remove(a)
        put(Path('work/p03/E05.json'),dict(status=status,pending=pending,**FLAGS))
        if pending:time.sleep(45)
if __name__=='__main__':
    assert os.environ.get('CODEX_HOOK')=='0'
    if len(sys.argv)==1:queue()
    else:
        from p03.rigid import evaluate,qualification
        a=sys.argv[1]
        assert os.environ.get('W61_SLOTS') and a in PPO and qualification()['passed']
        name,seed=a.split('-')
        rec=find(a)
        dst=Path('work/p03')/('P03-dev-E05-'+a)
        r=evaluate(name,int(seed),rec,early_out=dst)
        put(dst/'summary.json',dict(r,passed=False,source=head(),checkpoint_update=128,training=rec['physical_id'],**FLAGS))
        print(json.dumps(r,allow_nan=False))
