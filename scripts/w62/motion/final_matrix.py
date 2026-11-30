"""Matched independent material/entry histories, and independently initialized local MPC restarts."""
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
from w62.motion.dispatch import POOL,LIVE_POOL,BASE


def main():
    rev=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','--short=10','HEAD'],text=True).strip()
    directory=BASE/('matrix-'+rev);directory.mkdir(exist_ok=True,parents=True)
    records=[]
    for case in 'AB':
        for m in ('fixed','library','cpg_style','w61_decoder','b1','b1_material'):
            for h in (('shared','private','reset') if m=='b1_material' else ('shared',)):
                records.append((f'b-{m}-{case.lower()}-{h}-heldout',['--case',case,'--lane','b','--method',m,
                                                           '--heldout','--visibility',h],0))
        for budget in ('candidate','clock'):
            records.append((f'c-multistart-{case.lower()}-{budget}',['--case',case,'--lane','c','--method',
                                      'multistart','--budget',budget],2600))
    active={}
    while True:
        for key,(proc,log) in list(active.items()):
            if proc.poll() is not None:
                log.close();(directory/(key+'.exit')).write_text(str(proc.returncode))
                del active[key]
        pending=[r for r in records if not (directory/(r[0]+'.exit')).exists() and r[0] not in active]
        gate=json.loads((LIVE_POOL/'capacity-target.json').read_text())['target']
        retiring=len(records)-len(pending)-len(active)
        temp=directory/'queue.writing';temp.write_text(json.dumps(dict(revision=rev,planned=len(records),gate='ready',
             selection_width=gate,active=list(active),retired=retiring,registrations=records,
             deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False))+'\n')
        temp.replace(directory/'queue.json')
        if not (pending or active):break
        for key,args,gpu in pending[:max(0,gate-len(active))]:
            log=(directory/(key+'.log')).open('a')
            cmd=[sys.executable,str(POOL),'--runtime',str(ROOT),'--job',f'w62-motion-{rev}-{key}',
                 '--slots','1','--cores','1','--ram-gib','3','--gpu-mib',str(gpu),'--scratch-gib','1',
                 '--',sys.executable,'scripts/w62/motion/study.py','--out',str(directory/key),*args]
            active[key]=(subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT),log)
        time.sleep(20)


if __name__=='__main__':main()
