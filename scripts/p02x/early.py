"""Adopt only the registered, unissued B search case on one idle CPU."""
from .resident import ROOT,DATA,PLAN,POOL,FLAGS,head,put,read
from .ladder import sha
from .storage import check,now
import sys,json
cfg=read(PLAN/'early-repair.json')
d=ROOT.parent/('MCP-RL-p02x-'+cfg['prior_source'][:12])/'work/p02x'
old=read(d/'graph.json')
keys=[k for k in cfg['tasks'] if k.startswith('L7_')]

def inherit(claim):
    check(old['sha']==cfg['prior_source'] and old['hash']==cfg['prior_graph'],'search graph')
    state=read(d/'state.json')
    rows=state['tasks']
    for k in keys:
        check(k not in rows and cfg['tasks'][k]==old['tasks'][k],'already issued or changed '+k)
        check(not list((POOL/'jobs').glob('p02x-'+old['hash'][:12]+'-'+k+'-*.json')),k)
        check((d/('HOLD_'+k)).exists()!=claim,'ownership '+k)
    for f in ['scripts/p02x/ladder.py','scripts/p02x/intervene.py','experiments/terrain_memory/p02x/search80.json']:
        check(sha(d.parents[1]/f)==sha(ROOT/f),'changed '+f)
    r=rows['L3B_search_window'];f=d/'L3B_search_window.json'
    check(state['hash']==old['hash'] and r['state']=='done' and r['passed'] and sha(f)==r['sha256'],'window')
    if claim:
        for k in keys:
            with (d/('HOLD_'+k)).open('x') as h:h.write(head()+'\n')
        put(DATA/'handoff.json',dict(at=now(),source=head(),adopted=keys,old=old['sha'],**FLAGS))
    else:
        check(all((d/('HOLD_'+k)).read_text().strip()==head() for k in keys),'different owner')
    return dict(ok=True,passed=True,original_sha256=sha(f),prior_source=old['sha'],new_physics_steps=0)
if __name__=='__main__':print(json.dumps(inherit(sys.argv[1]=='claim')))
