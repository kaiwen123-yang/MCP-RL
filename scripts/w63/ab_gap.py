"""Two fixed timing laws on the identical measured source/fork; preserves v1 denominators."""
from pathlib import Path
import sys
from w63.ab_jobs import DEV,SEEDS


def jobs(root):
    out=[]
    for mat in DEV:
        for case in ('A','B'):
            job=f'w63-b-gap-v2-m{mat}-{case}'
            out.append(dict(id=job,lane='B',slots=1,scratch_gib=4.1,deps=[],argv=[sys.executable,'-m','w63.ab_gap',str(mat),case,job]))
    return out


class FixedTiming:
    def __init__(self,method,gap):
        self.method,self.gap=method,gap
    def __call__(self,ctx):
        target=ctx['target']
        if target is None: return 0,0.,[0.,0.]
        departure=target['release_s']
        if departure is None:
            return (1,0.,[0.,0.]) if self.method=='stable_wait' else (3,0.,[0.,.01])
        remaining=self.gap-(ctx['t']-departure)
        if remaining<=.06: return 0,0.,[0.,0.]
        if self.method=='stable_wait' and ctx['mask'][2]:
            return 2,min(12.,remaining),[0.,0.]
        # The second fixed controller walks around the reserved footprint and
        # selects a directed reload on the first available transfer at the target time.
        return (1,0.,[0.,0.]) if self.method=='stable_wait' else (3,0.,[0.,.01])


def main(mat,case,job):
    from w63.ab_physics import acquire,fork_query,save
    store=Path('work/w63/jobs')/job
    w=acquire(store/'support',case,mat,SEEDS[0])
    receipt=dict(id=job,case=case,specimen=mat,version='B-gap-v2-two-fixed-timing-laws-one-dynamic-target',
                 support_sha=w.prefix_sha,acquisition_steps=w.joint.physics_steps,planned_queries=6,queries=[],
                 deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
    save(store/'prefix.json',receipt)
    for method in ('stable_wait','detour_rephase'):
        for gap in (.5,2.,8.):
            branch=store/f'{method}-{gap}'
            r=fork_query(w,branch,FixedTiming(method,gap),task='revisit',target='dynamic',gap=gap)
            receipt['queries'].append(dict(method=method,gap=gap,source_missing=r['source_missing'],
                  success=r['success'],query_steps=r['query_steps'],reason=r['reason'],result=str(branch/'result.json')))
            save(store/'running.json',receipt)
    receipt.update(physics_steps=w.joint.physics_steps+sum(q['query_steps'] for q in receipt['queries']),
                   real_queries=sum(q['query_steps']>0 for q in receipt['queries']),used=0,policy_updates=0)
    save(store/'receipt.json',receipt)


if __name__=='__main__':
    mat,case,job=sys.argv[1:]
    main(int(mat),case,job)

