"""Schedule all five methods over the same disturbance/case matrix after common X qualification."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
POOL=Path('/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool')
LEASE=Path('/root/autodl-tmp/MCP-RL-w62/scripts/w61/lease.py')
SPEC=json.loads((ROOT/'experiments/terrain_memory/w62/d-dynamics.json').read_text())
STAMP=subprocess.check_output(['git','rev-parse','--short=10','HEAD'],cwd=ROOT,text=True).strip()
OUTPUT=ROOT/'work/w62-results'/'d-matrix'
OUTPUT.mkdir(exist_ok=True,parents=True)


def read(p):
    return json.loads(p.read_text())


def stages(common):
    base=common.name
    for case in 'ab':
        p=common/'episodes'/f'{base}-{case}-e60.json'
        if p.exists() and read(p).get('stage_status')!='passed':
            return 'blocked',str(p)
        prev=common/'episodes'/f'{base}-{case}-e30.json'
        if prev.exists() and read(prev).get('stage_status')!='passed':
            return 'blocked',str(prev)
    return ('ready',str(common)) if all((common/'episodes'/f'{base}-{c}-e60.json').is_file() for c in 'ab') else ('waiting',str(common))


def main(common):
    active={}
    seen=None
    while True:
        state,evidence=stages(common)
        done=[];blocked=[];ready=[]
        for level in ('E30','E60'):
            for disturbance in SPEC['disturbances']:
                for method in SPEC['methods']:
                    for case in 'AB':
                        if (method,disturbance)==('base','nominal'):
                            continue # Exact X A/B stages are the base nominal cell.
                        stem=f'w62-d-{method}-{disturbance}-{STAMP}'
                        job=f'{stem}-{case.lower()}-{level.lower()}'
                        output=ROOT/'work/w62-results'/stem/'episodes'/(job+'.json')
                        if output.is_file():
                            done.append((job,read(output).get('stage_status')));continue
                        admission=POOL/'jobs'/(job+'.json')
                        if admission.is_file() and read(admission)['state']=='ended':
                            blocked.append((job,'execution_initialization_or_record_interruption'));continue
                        if state!='ready':
                            blocked.append((job,'X_'+state));continue
                        if level=='E60':
                            pred=output.with_name(stem+'-'+case.lower()+'-e30.json')
                            if not pred.is_file() or read(pred).get('stage_status')!='passed':
                                blocked.append((job,'own_E30_pending_or_failed'));continue
                        ready.append((method,disturbance,case,level,job))
        for name,p in list(active.items()):
            if p.poll() is not None: del active[name]
        counts=Counter(label for _,label in done)
        key=(state,tuple(done),tuple(blocked),tuple(sorted(active)))
        if key!=seen:
            summary=dict(asof=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),X=state,prerequisite=evidence,
                reused_nominal_base=common.as_posix(),planned=100,
                completed=done,unstarted_or_blocked=blocked,active_lease_jobs=sorted(active),ready=len(ready),
                deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
            path=OUTPUT/'state.json';tmp=path.with_suffix('.pending')
            tmp.write_text(json.dumps(summary,indent=2)+'\n');tmp.replace(path);seen=key
            print(summary['asof'],state,dict(counts),len(ready),'ready',len(active),'submitted',flush=True)
        if state=='blocked' or (state=='ready' and not active and not ready):
            return
        # Shared lock manager remains authoritative. Keep a rolling admission window:
        # unclog it as soon as other lanes consume capacity, never kill current work.
        policy=read(POOL/'capacity.json');target=POOL/'capacity-target.json'
        width=min(read(target)['target'],policy.get('trial_ceiling',policy['physical_slots'])) if target.is_file() else policy['physical_slots']
        owners=0
        for p in (POOL/'jobs').glob('w62-*.json'):
            rec=read(p)
            if rec['state']=='running' and rec['job'] not in active: owners+=len(rec.get('slots',[]))
        headroom=max(1,width-owners)
        for method,disturbance,case,level,job in ready:
            if len(active)>=headroom:break
            if job in active:continue
            stream=(OUTPUT/(job+'.log')).open('a')
            cmd=[sys.executable,str(LEASE),'--runtime',str(ROOT),'--job',job,'--slots','1',
                 '--cores','1.3','--ram-gib','2.5','--scratch-gib','2' if level=='E30' else '4',
                 '--',sys.executable,'-u','scripts/w62/qualify.py','--case',case,'--controller','c0',
                 '--d-method',method,'--disturbance',disturbance,'--level',level]
            active[job]=subprocess.Popen(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            stream.close()
        time.sleep(15)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--qualified-common',required=True,type=Path)
    main(p.parse_args().qualified_common)
