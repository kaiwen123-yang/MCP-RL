"""Pre-registered common-prefix W63 P1 robot queries; each fork preserves full native state."""
from pathlib import Path
import sys

DEV=tuple(range(630801,630805))
SEEDS=(63091,63092)


def p1id(specimen,seed,case):
    return f'w63-b-task-m{specimen}-s{seed}-{case}'


def jobs(root):
    result=[]
    for specimen in DEV:
        for case in ('A','B'):
            for kind,seed in [('task',s) for s in SEEDS]+[('gap',SEEDS[0])]:
                name=p1id(specimen,seed,case) if kind=='task' else f'w63-b-gap-m{specimen}-{case}'
                result.append(dict(id=name,argv=[sys.executable,'-m','w63.ab_jobs',kind,str(specimen),
                             str(seed),case,name],slots=1,deps=[],scratch_gib=2.8 if kind=='task' else 4.1))
    return result


class Protocol:
    def __init__(self,protect=False,gap=None):
        self.protect,self.gap=protect,gap

    def __call__(self,ctx):
        t=ctx['t'];r=ctx['target'];hold=.05;offset=[0.,0.]
        if r is None or not self.protect and self.gap is None:
            return 0,hold,offset
        if r['release_s'] is None:
            return 1,hold,offset
        remain=(self.gap if self.gap is not None else 2.)-(t-r['release_s'])
        if remain>.06 and ctx['mask'][2]:
            return 2,min(12.,remain),offset
        if remain>.0:
            return 1,hold,offset
        return 0,hold,offset


def main(kind,specimen,seed,case,name):
    from w62.motion.world import save
    from w63.ab_physics import acquire,fork_query
    store=Path('work/w63/jobs')/name
    store.mkdir(parents=True,exist_ok=True)
    w=acquire(store/'support',case,specimen,seed)
    if kind=='task':
        branches=[(tar+'-'+tim,tar,tim=='protect',None) for tar in ('fixed','dynamic') for tim in ('natural','protect')]
    else:
        branches=[(tar+'-'+str(g),tar,True,g) for tar in ('fixed','dynamic') for g in (.5,2.,8.)]
    receipt=dict(id=name,case=case,development_material=specimen,initial_seed=seed,
                planned_queries=len(branches),acquisition_steps=w.joint.physics_steps,
                prefix_s=float(w.data.time),prefix_sha256=w.prefix_sha,queries=[],
                deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    save(store/'prefix.json',receipt)
    for ident,tar,protect,gap in branches:
        r=fork_query(w,store/ident,Protocol(protect,gap),task='revisit',target=tar,gap=gap)
        receipt['queries'].append(dict(id=ident,source_missing=r['source_missing'],success=r['success'],
              query_steps=r['query_steps'],reason=r['reason'],result=str(store/ident/'result.json')))
        save(store/'running.json',receipt)
    receipt.update(real_queries=sum(x['query_steps']>0 for x in receipt['queries']),
                   physics_steps=w.joint.physics_steps+sum(x['query_steps'] for x in receipt['queries']),
                   used=0,policy_updates=0)
    save(store/'receipt.json',receipt)


if __name__=='__main__':
    kind,mat,seed,case,name=sys.argv[1:]
    main(kind,int(mat),int(seed),case,name)

