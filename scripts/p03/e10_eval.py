"""Two original panels, identical 50Hz assessment and stop metrics for every E10 arm."""
import sys
import numpy as np
from p03.factor_eval import *
from p03.cmd_post import derive,report
def run_eval(arm,seed,epoch):
    import torch
    from p02x.rigid_train import qualification
    check(qualification()['passed'],'plant')
    torch.set_num_threads(1)
    cfg=check_job('mirror',seed)
    state,d=load_policy('E10',arm,seed,epoch)
    base=OUT/d['training']
    check(state['driver']==sha(ROOT/'scripts/p03/e10_train.py') and state['observation_arm']=='mirror','identity')
    out=OUT/job(f'E10eval-{arm}-{seed}-{epoch}')
    out.mkdir(exist_ok=False)
    d.update(id=out.name,checkpoint_update=epoch,pilot=False,training=str(base),source_files=provenance(),
        legacy_config=sha(PLAN/'evaluation-repair.json'),new_rule=legacy.NEW_RULE,pid=os.getpid())
    save(out/'issued.json',d)
    sim=Plant(384,cfg)
    actor=net(12)
    actor.load_state_dict(state['actor'])
    actor.eval()
    results={}
    for panel in ('legacy','commands'):
        save(out/'status.json',dict(d,state='evaluating',panel=panel))
        results[panel]=legacy.run_panel(sim,actor,'mirror',panel,out)
        save(out/(panel+'.json'),results[panel])
    with np.load(out/'commands.npz') as z:x=dict(z)
    cases,stability=analyze(x)
    old=derive(x)
    for k in ('original','original_stop','settled','before','speed','progress','joint'):
        check(np.array_equal(cases[k],old[k]),'gate mismatch')
    np.savez_compressed(out/'cases.npz',**cases)
    result=dict(d,ok=True,state='done',panels=results,requested=768,stop=stability,
        completed=sum(r['completed'] for r in results.values()),physics_steps=sum(r['physics_steps'] for r in results.values()),
        prior_counts=report(old,np.ones(384,bool))['counts'],case_sha=sha(out/'cases.npz'))
    save(out/'summary.json',result)
    save(out/'status.json',result)
    print(result['prior_counts'])
if __name__=='__main__':run_eval(sys.argv[1],*map(int,sys.argv[2:]))
