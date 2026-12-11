"""Summarize the time and domain contrasts on actual fixed-datum curves."""
import json,os,sys
from .bed import metric
from .resident import read,DATA,PLAN
from .storage import check

def run(label):
    group=read(PLAN/(os.environ['P02_SERIES']+'-repair.json'))
    compare=group['contrasts'][label]
    out={}
    for key,(a,b) in compare.items():
        x=read(DATA/(a+'.json'));y=read(DATA/(b+'.json'))
        check(all(x[f]==y[f] for f in ('initial','source_sha256','device','contact','points_per_cell',
            'diameter_mm','density_kg_m3','young_Pa','phi_deg','stroke_s','wait_s','datum','clearance_m','bin_width_s')),'confounded panel')
        m=metric(x,y)
        out[key]=dict(**m,first=a,reference=b,impulses=[x['impulse_Ns'],y['impulse_Ns']],
           surface_start_mm=[q['metrology'][1]['surface_at_start_mm'] for q in (x,y)],
           load_free=[q['pause_force_max_N'] for q in (x,y)],boundary_work_J=[q['buffer_dissipated_J'] for q in (x,y)])
    return dict(ok=True,passed=all(x['passed'] for x in out.values()),pairs=out,calibrated=False,M1=False,
        scope='diagnostic comparison within a fixed physical stroke; preserving the original matrix')
if __name__=='__main__':print(json.dumps(run(sys.argv[1]),allow_nan=False))
