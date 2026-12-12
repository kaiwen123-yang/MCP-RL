"""The unmodified force module uses sibling imports. Isolate it per W61 job."""
from pathlib import Path
import os,sys,subprocess,json
from p02x.resident import ROOT,read,put,head,POOL
from p02x.ladder import sha
sys.path.insert(0,str(Path(__file__).parent/"force"))
import go2_force as g
def job(tag):return 'P04-dev-force-'+tag
def parent(tag):
    t=read(POOL/'jobs'/(job(tag)+'.json'))
    assert t['state']=='ended' and t['exit_code']==0
    return Path(t['runtime'])/'work/p04'/job(tag)
def main(tag):
    assert os.environ.get('W61_SLOTS') and os.environ['CODEX_HOOK']=='0'
    root=ROOT/'work/p04'/job(tag)
    root.mkdir(exist_ok=False)
    if tag=='prepare':
        sys.argv=['go2_force.py','prepare','--out',str(root)]
        g.main()
        proof=root/'cache/manifest.json'
    elif tag=='summary':
        cache=parent('prepare')/'cache'
        for m,s in g.commands():
            d=g.location(root,m,s)
            d.symlink_to(parent(d.name)/d.name,target_is_directory=True)
        g.summary(cache,root)
        proof=root/'ledger.json'
    else:
        (m,s),=[(m,s) for m,s in g.commands() if g.location(root,m,s).name==tag]
        cache=parent('prepare')/'cache'
        sys.argv=['go2_force.py','one','--cache',str(cache),'--out',str(root),'--method',m,'--device','cpu']
        if s:sys.argv+=['--seed',str(s)]
        g.main()
        proof=root/tag/'scores.json'
    put(root/'receipt.json',dict(id=root.name,source=head(),proof=str(proof),sha256=sha(proof),offline=True))
if __name__=='__main__':main(sys.argv[1])
