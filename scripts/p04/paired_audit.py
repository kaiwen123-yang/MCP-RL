"""One read-only leased replay on the closed roster; emit only scores and provenance."""
from pathlib import Path
from p02x.resident import ROOT,POOL,head,read,put,FLAGS
from p02x.ladder import sha
import os,sys
def main(scope):
    assert scope in ('joint','domains') and os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0'
    k='P04-dev-review-'+scope
    out=ROOT/'work/p04'/k
    assert (out.parent/(k+'.issued')).read_text().strip()==head()
    if scope=='joint':
        from p04.closed_audit import audit
        base=ROOT.parent/'MCP-RL-p04-795ea18a21a8/work/p04/joint/status.json'
        assert read(base)['complete'] and not read(base)['issues']
        assert read(POOL/'jobs/P04-dev-CLpermit-05.json')['state']=='ended'
    else:
        from p04.closed_domain_audit import audit
        base=ROOT.parent/'MCP-RL-p04-106940d4227a/work/p04/domains/status.json'
        assert read(base).get('finished')
    out.mkdir(exist_ok=False)
    put(out/'issued.json',dict(id=k,scope=scope,sha=sha(base),source=head(),**FLAGS))
    result=audit(replay=True)
    assert result['replay']
    put(out/'summary.json',result)
    ok=not result['issues']
    if scope=='joint':
        ok=ok and not result['pending'] and sum(x.get('closed',0) for x in result['parents'])==len(result['branches'])
    else:
        ok=ok and result['planned_branches']==24 and len(result['rows'])==12
    put(out/'receipt.json',dict(id=k,source=head(),ok=ok,scope=scope,sha256=sha(out/'summary.json'),
        physical_updates=0,optimizer_steps=0,counts=result['counts'],**FLAGS))
    print(result['counts'],result['issues'])
if __name__=='__main__':main(sys.argv[1])
