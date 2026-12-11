"""Transfer only unissued control cases. Original long runs retain their native evaluator."""
from pathlib import Path
from .resident import DATA,PLAN,ROOT,POOL,read,put,LIVE,head,FLAGS
from .follow import V1
from .storage import check,now
from .ladder import sha
B=ROOT.parent/'MCP-RL-p02x-465c2db47fe1/work/p02x'
RESERVE=('L7_delay_bias_B_E600','L7_combined_A_E600')
ASSIST=('L7_assist40_E30','L7_assist80_E30')
def tasks():
    return read(PLAN/'control-repair.json')['tasks']

def marker(k):
    return 'P02 control handoff '+head()+' '+k+'\n'

def take():
    transfer=read(PLAN/'control-repair.json')
    for d,keys in ((B,transfer['adopt']),(V1,RESERVE)):
        graph=read(d/'graph.json')
        check(graph['hash']==transfer['graphs'][d.parent.parent.name],'wrong source')
        state=read(d/'state.json')['tasks']
        for k in keys:
            check(k in graph['tasks'] and k not in state and not (d/('HOLD_'+k)).exists(),k)
            check(not list((POOL/'jobs').glob('p02x-'+graph['hash'][:12]+'-'+k+'-*.json')),k)
    for d,keys in ((B,transfer['adopt']),(V1,RESERVE)):
        for k in keys:
            with (d/('HOLD_'+k)).open('x') as s:s.write(marker(k))
    put(DATA/'owner.json',dict(source=head(),claimed=transfer['adopt'],reserved=RESERVE,at=now(),**FLAGS))

def prior(rows):
    old=read(V1/'state.json')['tasks']
    source=read(B/'state.json')['tasks']
    owner=read(DATA/'owner.json')
    check(owner['source']==head(),'control handoff source')
    for k in owner['claimed']:
        check(k not in source and (B/('HOLD_'+k)).read_text()==marker(k),'duplicate owner '+k)
    if all(rows.get(k,{}).get('state') in ('done','issue') for k in ASSIST):
        if not (DATA/'returned.json').exists():
            for k in RESERVE:
                h=V1/('HOLD_'+k)
                if h.exists():
                    check(h.read_text()==marker(k),'different hold')
                    h.unlink()
            put(DATA/'returned.json',dict(at=now(),original_E600=RESERVE,source=head()))
    return old

def available(k,t,old):
    # Only one controller case here. The old two-core lane may be serving
    # the event planner plus a simultaneous long route. Never exceed two.
    if t['lane']!=7:return True
    running=[name for name,r in old.items() if name.startswith('L7_') and r['state'] in LIVE]
    if len(running)>=2:return False
    if 'L7_B3' in running and (DATA/'returned.json').exists():
        for key in RESERVE:
            if key not in old and old.get(key.replace('_E600','_E300'),{}).get('passed') is True:
                return False
    return True
if __name__=='__main__':take()
