"""Compare serial and single larger batched dispatch of the two registered charts on the same real inputs."""
import time
from pathlib import Path

import numpy as np
import torch

from common import CFG,WORK,ROOT,REL,read,write
from kernel import sweep,inputs,pool_actions,targets,project,finish
from measure import prepare
from system import assemble,factor


def together(rows,factors):
    parts={}
    for chart in ('native','release'):
        s,fac=inputs(rows,factors[chart],'cuda')
        a,mode=pool_actions(s,'cuda')
        g,cost,outside,seen,cross=targets(s,fac,a,mode,'cuda',chart)
        parts[chart]=(s,fac,a,mode,g,cost,outside,seen,cross)
    fields=('B','low','high','scales','Minv','constant_violation')
    joint={k:torch.cat([part[1][k] for part in parts.values()]) for k in fields}
    y,viol=project(joint,torch.cat([part[4] for part in parts.values()]),CFG['admm_steps'])
    n=len(rows)
    return {c:finish(*v,y[i*n:(i+1)*n],viol[i*n:(i+1)*n]) for i,(c,v) in enumerate(parts.items())}


def measure():
    torch.set_num_threads(1)
    candidates=[read(p) for p in sorted((WORK/'manifests').glob('*.json'))]
    exposed=[m for m in candidates if m['phase']=='train' and m.get('common_state') and m['first_distinct'] is not None]
    cases=[exposed[0],next(m for m in exposed if m['specimen']!=exposed[0]['specimen'])]
    rows_out=[]
    for case,order in zip(cases,(('serial','fused'),('fused','serial'))):
        rows=prepare(case);factors={c:[factor(assemble(r,c=='release')) for r in rows] for c in ('native','release')}
        stats={};out={}
        for method in order:
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
            t=time.perf_counter()
            if method=='fused':result=together(rows,factors)
            else:result={c:sweep(rows,factors[c],'cuda',c) for c in factors}
            torch.cuda.synchronize()
            stats[method]=dict(end_to_end_s=time.perf_counter()-t,allocated_B=torch.cuda.max_memory_allocated(),
                reserved_B=torch.cuda.max_memory_reserved(),actual_programs=sum(x['attempts'] for x in result.values()))
            out[method]=result
        scores=max(np.max(abs(out['serial'][c]['score']-out['fused'][c]['score'])) for c in factors)
        residual=max(np.max(abs(out['serial'][c]['violation']-out['fused'][c]['violation'])) for c in factors)
        same=all(np.array_equal(out['serial'][c]['violation']<=CFG['hard_absolute_tolerance'],out['fused'][c]['violation']<=CFG['hard_absolute_tolerance']) for c in factors)
        rows_out.append(dict(key=case['key'],states=len(rows),order=order,by_method=stats,score_max_difference=float(scores),
                   max_original_residual_difference=float(residual),admissible_actions_identical=same,
                   serial_over_fused=stats['serial']['end_to_end_s']/stats['fused']['end_to_end_s']))
    preferred='fused' if all(r['admissible_actions_identical'] and r['score_max_difference']<1e-8 and r['serial_over_fused']>1.02 for r in rows_out) else 'serial'
    write(ROOT/REL/'chart-throughput.json',dict(cases=rows_out,selection=preferred,budget_GiB=CFG['gpu_window_gib'],
        selected_for_future_batches=True,new_physical_steps=0,scope='Same actual rows and both complete registered candidate grids in opposite measurement orders. Excludes the common CPU assembly in both variants.'))
    print(preferred,[(r['serial_over_fused'],r['by_method']['fused']['allocated_B']/2**30) for r in rows_out],flush=True)


if __name__=='__main__':measure()
