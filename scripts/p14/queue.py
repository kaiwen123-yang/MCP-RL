"""P14 immutable owner, historical publication protocol, no wall deadline."""
import os,sys,importlib,re
from p12 import engine
from p10 import reclaim
from .common import frozen,check,read,W,ROOT,POOL,sha

def eligible(k,name,scope):
    # Allow only recoverable bulky telemetry of completed, passing paths.
    if not k.startswith(scope.PREFIX+'control-') or not re.fullmatch(
        r'run-[a-z0-9_]+/(?:w55-f/(?:control|drift|w62-horizons)-[0-9]+|actuation-[0-9]+|material-[0-9]+)\.npz',name):
        return False
    root=W/k/name.split('/')[0]
    meta=read(root/'result.json')
    return (meta.get('success') and meta.get('steps_verified') and
        meta['hard']['bad_ticks']==0 and (root/'motion.npz').is_file()
        and (root/'trajectory.npz').is_file() and (root/'events.json').is_file())

def main():
    tag=os.environ['P14_LANE']
    check(tag in ('a','b','r','t','u','v','e','f','g','h','i','j','k','l','m','n','n2','o','p','p2','s','p3','q','y','s2','z','x','x2','p4','q2','x3','p5','z2','s3','a2','s4','j2','b2','c2','v2','v3','z3','v4','z4','v5','j3','d2','d3','g2','w2','g3','w3','w4','d4','e4','j4','b4','d5','w5','z5','e5','t4','l4','g4','e6','h4','a5','d6','u5','k5','h5','c6','k6','u6','k7','b5','t5','h7','k8','j8','r8','v8','m8','n8','o8','p8','q8','r9','t9'),'lane')
    plan=importlib.import_module('p14.'+tag)
    check(plan.LABEL=='P14'+tag.upper()+(f'-e{plan.ledger.epoch:03d}' if hasattr(plan,'ledger')and plan.ledger.epoch else ''),'identity')
    if sys.argv[1:]==['register']:
        print(plan.load(True)[1])
        return
    engine.plan=plan
    engine.frozen=frozen
    if sys.argv[1:2]==['worker']:
        from p10.worker import main as worker
        from .meter import instrument
        worker(sys.argv[2],plan,engine,instrument(plan.run) if tag in ('t','u','v','e','f','g','h','i','j','k','l','m','n','n2','o','p','p2','s','p3','q','y','s2','z','x','x2','p4','q2','x3','p5','z2','s3','a2','s4','j2','b2','c2','v2','v3','z3','v4','z4','v5','j3','d2','d3','g2','w2','g3','w3','w4','d4','e4','j4','b4','d5','w5','z5','e5','t4','l4','g4','e6','h4','a5','d6','u5','k5','h5','c6','k6','u6','k7','b5','t5','h7','k8','j8','r8','v8','m8','n8','o8','p8','q8','r9','t9') else plan.run)
    elif sys.argv[1:]==['storage']:
        reclaim.eligible=eligible
        reclaim.main(plan,engine,plan.LABEL+'-reclaim.lock')
    else:
        # Do not veto a different GPU process. W61 checks free GPU, cgroup and storage.
        base=engine.submit
        def shared(rows,tasks,rev,stamp,kids,active,backlog,free,foreign,load):
            if (POOL.parent/'P13-HOLD').exists():return
            return base(rows,tasks,rev,stamp,kids,active,backlog,free,[],load)
        engine.submit=shared
        engine.main()

if __name__=='__main__':
    main()
