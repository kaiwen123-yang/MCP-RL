"""B0/B1 × D0/D1 on the original independent A/B qualification sequence."""
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
from w62.motion.dispatch import POOL, ready

levels=['E30','E60','E300','E600']
rev=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','--short=10','HEAD'],text=True).strip()
book=ROOT/'work/w62-results/bd-original-queue';book.mkdir(exist_ok=True,parents=True)
active={}


def next_level(case,gait,d):
    run=f'w62-bd-{gait}-{d}-{rev}'
    for level in levels:
        job=f'{run}-{case.lower()}-{level.lower()}'
        path=ROOT/'work/w62-results'/run/'episodes'/(job+'.json')
        if path.exists():
            if json.loads(path.read_text())['stage_status']!='passed':return
        elif not (book/(job+'.exit')).exists():
            return level,job
        else:return


def main():
    rows=list(itertools.product(('A','B'),('library','b1_material'),('base','geometry_phase')))
    while True:
        for job,(proc,log) in list(active.items()):
            if proc.poll() is not None:
                (book/(job+'.exit')).write_text(str(proc.returncode)+'\n')
                log.close();del active[job]
        candidates=[(case,b,d,*nxt) for case,b,d in rows if (nxt:=next_level(case,b,d)) is not None]
        gate=ready()
        (book/'queue.json').write_text(json.dumps(dict(ready=gate,remaining=candidates,workers=list(active),
            deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))+'\n')
        if gate=='blocked_common_E60' or not (active or candidates):break
        if gate=='ready':
            for case,gait,d,level,job in candidates:
                if job in active:continue
                cmd=[sys.executable,str(POOL),'--runtime',str(ROOT),'--job',job,'--slots','1','--cores','1',
                     '--ram-gib','3','--gpu-mib','1300','--scratch-gib',
                     {'E30':'0.9','E60':'1.8','E300':'9','E600':'18'}[level],'--',
                     sys.executable,'scripts/w62/qualify.py','--case',case,'--controller','c0','--level',level,
                     '--gait',gait,'--d-method',d,'--disturbance','nominal']
                log=(book/(job+'.log')).open('a');active[job]=(subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT),log)
        time.sleep(20)


if __name__=='__main__':main()
