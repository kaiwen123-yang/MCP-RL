"""Recover first-window legacy-evaluator clocks from the last 5 kHz sample of sealed chunks."""
import json
import numpy as np

from w62.pool_workload import POOL, clock_paths, job_family
from w62.width_measurement import WORK, SAMPLES


def main():
    rows=[json.loads(s) for s in SAMPLES.read_text().splitlines() if s.strip()]
    missing={job for r in rows for job in set(r['slots'].values())-{s['job'] for s in r['streams'].values()}
             if job.startswith('w62-e-final-')}
    records={}
    for job in missing:
        paths=clock_paths(json.loads((POOL/'jobs'/(job+'.json')).read_text()))
        path=next(p for p in paths if p.is_file())
        chunks=[]
        for p in path.parent.glob('material-[0-9][0-9][0-9][0-9].npz'):
            t=p.stat().st_mtime
            if rows[0]['wall']-120<=t<=rows[-1]['wall']:
                with np.load(p) as z:
                    foot=z['foot']
                    if len(foot):chunks.append([t,float(foot[-1,1]),p.name])
        records[job]={'path':str(path),'family':job_family(job),'chunks':sorted(chunks)}
    out=WORK/'initial-native-clocks.json'
    out.write_text(json.dumps(dict(scope='Completed 5 kHz blocks, exact last material clock and filesystem close time. Used only before direct native live capture.',
                                 last_wall=rows[-1]['wall'],jobs=records),indent=2)+'\n')


if __name__=='__main__':main()
