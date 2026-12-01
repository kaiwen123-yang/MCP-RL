"""Read W62 physical clocks across collectors, support clones and native evaluations."""
from pathlib import Path
import json
import os
import re
import time

from w61.lease import POOL

BASE=Path('/root/autodl-tmp/MCP-RL-w62')
E_STUDY='w62-e-b0-execution-v1'
CONTROL_CLOCK_FIELDS=('physical_time_s','physical_s')


def read(path):
    return json.loads(path.read_bytes())


def job_family(job):
    if job.startswith('w62-e-streams-'):return 'E training'
    if job.startswith('w62-e-response-'):return 'E response'
    if job.startswith('w62-e-curve-'):return 'E curve'
    if job.startswith('w62-e-final-'):
        return 'E mechanism' if re.search(r'-(short|recovered)-',job) else 'E original'
    if job.startswith('w62-e-history-'):return 'E history'
    if job.startswith('w62-f16-'):
        return 'F '+next((p for p in ('train','final','factorial','development') if '-'+p+'-' in job),'other')
    if job.startswith(('w62-d-','w62-bd-','w62-c0-','w62-reduced-')):return 'native controller'
    return 'other'


def clock_paths(row):
    job=row['job'];cmd=row['command'];rt=Path(row['runtime'])
    if '--out' in cmd:
        base=Path(cmd[cmd.index('--out')+1])
        return [base/'live.json',*base.glob('*/live.json')]
    if job.startswith('w62-e-streams-') or job.startswith('w62-e-response-'):
        method,seed,version=cmd[-3:]
        head=rt/'work/w62/learning'/E_STUDY/(method.lower()+'-s'+seed)
        if job.startswith('w62-e-response-'):return list((head/f'geometry-{int(version):03d}').glob('*/live.json'))
        return list(head.glob(f'train-{int(version):03d}-*/*/live.json'))
    if job.startswith('w62-f16-'):
        phase,arm,seed,index=cmd[-4:]
        version=job.split('-')[2]
        path=BASE/'work/w62'/('w62-f16-world-response-'+version)/arm/seed/f'{phase}-{int(index):02d}'
        return list(path.glob('*/live.json'))
    if job.startswith('w62-e-final-'):
        # The separately versioned evaluator writes to the registered policy runtime's output root.
        policy=BASE.parent/'MCP-RL-w62-learning/work/w62/snapshots/93c793039076'
        case=re.sub(r'-[0-9a-f]{12}$','',job)
        return [root/'work/w62/learning'/E_STUDY/'final-originals'/case/'live.json' for root in {rt,policy}]
    return list((rt/'work/w62-results').glob('*/raw/'+job+'/live.json'))


def active_clocks(owners):
    streams={}
    for job in sorted(set(owners)):
        row=read(POOL/'jobs'/(job+'.json'))
        for path in clock_paths(row):
            try:
                with path.open() as f:
                    info=json.load(f)
                    written=os.fstat(f.fileno()).st_mtime
            except FileNotFoundError:
                continue
            position=next((info[k] for k in CONTROL_CLOCK_FIELDS if k in info),None)
            if position is not None:
                streams[str(path.resolve())]=dict(job=job,family=job_family(job),sim_s=float(position),written=written)
    return streams


def settled():
    training=BASE.parent/'MCP-RL-w62-learning/work/w62/snapshots/93c793039076/work/w62/learning'/E_STUDY
    if not (training/'training-lifecycle.json').is_file():return False
    index=BASE.parent/'MCP-RL-w62-publish/results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w62/index.json'
    return read(index).get('settlement',{}).get('can_finish_project_publisher',False)


def observe():
    from datetime import datetime
    import fcntl
    directory=BASE/'work/w62/dedicated-gpu'
    with (directory/'telemetry.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            # Slot files carry prior owners after release; the authoritative recorder obtains kernel flocks.
            row=read(BASE/'work/w62/pool/state.json')
            starts=time.time()
            streams=active_clocks(row['slots'].values())
            out=dict(wall=starts,shanghai=datetime.now().astimezone().isoformat(timespec='seconds'),target=row['width'],
                     slots=row['slots'],sample_wall=row['wall'],resources=row['resources'],streams=streams)
            with (directory/'clocks.jsonl').open('a') as f:f.write(json.dumps(out,separators=(',',':'))+'\n')
            if settled():return
            time.sleep(10)


if __name__=='__main__':observe()
