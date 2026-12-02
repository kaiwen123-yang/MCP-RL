"""Registered D original stages, C matched-response sources and same-matrix numerical analysis."""
from pathlib import Path
import sys

LEVELS=('E30','E60','E300','E600')
CASES=('A','B')
METHODS=('base','queue','transient','both')
DISTURBANCES=('nominal','load','friction','delay-only','bias-only','delay-bias','combined')


def jobs(root):
    specs=[]
    for dist in DISTURBANCES:
        for method in METHODS:
            for case in CASES:
                reused=method=='base' and dist not in ('delay-only','bias-only')
                previous=[]
                for i,level in enumerate(LEVELS[:1] if reused else LEVELS):
                    prefix='d' if reused else 'd2'
                    job=f'{prefix}-{method}-{dist}-{case.lower()}-{level.lower()}'
                    specs.append(dict(id=job,argv=[sys.executable,'scripts/w63/cd_qualify.py',method,dist,case,level],
                        slots=1,deps=previous,scratch_gib=0.01 if reused else [2,4,13,25][i],lane='D'))
                    previous=[job]
    specs.append(dict(id='d2-original-matrix-numerics',argv=[sys.executable,'scripts/w63/cd_numerics.py'],
                      slots=1,deps=[],scratch_gib=.02,lane='D'))
    for n in range(32):
        job=f'c-three-actions-{n:02d}'
        specs.append(dict(id=job,argv=[sys.executable,'scripts/w63/cd_response.py',str(n)],
                          slots=1,deps=[],scratch_gib=2.,lane='C'))
    specs.append(dict(id='c-matched-device-batches',argv=[sys.executable,'-m','w63.cd_batched'],
                      slots=1,deps=[f'c-three-actions-{i:02d}' for i in (0,8,16,24)],scratch_gib=.1,lane='C'))
    for dist in DISTURBANCES:
        for case in CASES:
            deps=[]
            for arm in METHODS:
                prefix='d' if arm=='base' and dist not in ('delay-only','bias-only') else 'd2'
                deps.append(f'{prefix}-{arm}-{dist}-{case.lower()}-e30')
            specs.append(dict(id=f'd-impact-{dist}-{case.lower()}',
                              argv=[sys.executable,'-m','w63.cd_metrics',dist,case],
                              slots=1,deps=[],after_terminal=deps,scratch_gib=.05,lane='D'))
    specs.append(dict(id='d-application-clock-matrix',argv=[sys.executable,'-m','w63.cd_metrics','clock-matrix'],
                      slots=1,deps=[],after_terminal=[r['id'] for r in specs if r['id'].startswith('d-impact-')],
                      scratch_gib=.1,lane='D'))
    return specs
