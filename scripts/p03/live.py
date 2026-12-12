"""Observe registered P03 jobs. Emits one compact JSON document per change."""
import json,datetime,subprocess,sys,time
from pathlib import Path
from p03.evidence import POOL,PLAN,BASE,root

def read(path):
    try:return json.loads(path.read_bytes())
    except (FileNotFoundError,ValueError):return {}

def stamp():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')

def sample():
    tmux=subprocess.run(['tmux','-L','p03dev','ls','-F','#{session_name}'],text=True,capture_output=True)
    out=dict(connected=True,server='autodl-d57',pool=str(POOL),socket='p03dev',tmux=tmux.stdout.splitlines(),
             formal=False,held=['W63 E3','W63 F3'],jobs={},deadline=None)
    keys=set(PLAN)|{f.stem[8:] for f in POOL.glob('P03-dev-*.json')}
    for k in sorted(keys):
        p=POOL/('P03-dev-'+k+'.json')
        d=read(p)
        row=dict(lease=str(p),state=d.get('state','not_issued'))
        for f in ('runtime','pid','slots','exit_code','started','ended'):
            if f in d:row[f]=d[f]
        paths=[]
        if k in PLAN:
            i,name=PLAN[k]
            if name:
                base=root(i)/'work/p03'/name
                paths=[base/z for z in ('status.json','progress.json','live.json','summary.json','result.json','assessment.json','audit.json','comparison.json')]
            else:
                group=k.split('-')[1]
                base=root(i)/'work/p03/F01'/group
                paths=[base/'status.json']
                if 'runtime' in d:
                    paths+=list(Path(d['runtime']).glob('work/w63/d-original/*/raw/*-'+k.split('-')[-1].lower()+'/live.json'))
                    paths.append(Path(d['runtime'])/'work/w63/jobs'/p.stem/'receipt.json')
        elif 'runtime' in d:
            base=Path(d['runtime'])/'work/p03'/('evidence' if k=='evidence' else p.stem)
            paths=[base/'status.json',base/'summary.json']
        else:base=None
        if base:row['root']=str(base)
        for path in paths:
            r=read(path)
            if not r:continue
            row['receipt']=str(path)
            for field in ('state status active valid ok passed valid_dev closed expected issued prefixes simulation_errors steps_closed '
                     'stage key substep total_substeps updates fits models windows physical_time_s phase physical_s update policy_decisions '
                     'feedback_steps physics_steps mean_reward speed_mae mean_vy abs_dy actor_delta total_falls total_full total_joint_limit_events '
                     'completed requested tracks controls physical_samples measured missing model_steps plant_steps valid_groups prefix_steps').split():
                if field in r and not isinstance(r[field],(dict,list)):row['result_'+field]=r[field]
            if 'branches' in r:row['closed_branches']=len(r['branches'])
            if k=='evidence':row.update(verified=r['verified'],failures=r['failures'],ready=r['ready'])
        if k=='CD01-run' or k.startswith('F03-'):
            clocks=[]
            for f in base.rglob('live.json'):
                a=read(f)
                if a.get('pid') and (Path('/proc')/str(a['pid'])).exists():
                    clocks.append([f.stat().st_mtime,str(f.parent.relative_to(base)),a['pid'],a.get('physical_s')])
            latest={}
            for _,name,pid,sim in sorted(clocks):latest[pid]=[name,sim]
            row['last_clock_by_pid']=latest
        out['jobs'][p.stem]=row
    return out

if __name__=='__main__':
    while True:
        out=sample()
        out['at']=stamp()
        print(json.dumps(out,ensure_ascii=True,separators=(',',':')),flush=True)
        if '--stream' not in sys.argv or not out['tmux']:break
        time.sleep(45)
