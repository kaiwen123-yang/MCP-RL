"""Serve the registered real B/C and component matrix on the single live D57 pool."""
import argparse
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
COMMON=Path('/root/autodl-tmp/MCP-RL-w62-control/work/w62/runtime-d80f11c1597f/work/w62-results/w62-c0-d80f11c159/episodes')
POOL=Path('/root/autodl-tmp/MCP-RL-w62/scripts/w61/lease.py')
LIVE_POOL=Path('/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool')
BASE=Path('/root/autodl-tmp/MCP-RL-w62-motion/work/w62/motion')


def cases():
    rows=[]
    def add(lane,method,case,vis='shared',budget='candidate',A='response',D='base'):
        key='-'.join((lane,method,case,vis,budget,A,D)).lower()
        if any(r['key']==key for r in rows):return
        rows.append(dict(key=key,lane=lane,method=method,case=case,vis=vis,budget=budget,A=A,D=D))
    # All release dependencies already have dedicated owners. Put the C
    # material exposures and the B×D cells up front as soon as X qualifies.
    for case in ('B','A'):
        for vis in ('shared','private','reset'):
            add('c','hybrid',case,vis)
        for b,d in itertools.product(('library','b1'),('base','geometry_phase')):
            add('b',b,case,D=d)
    for case in ('A','B'):
        for b in ('fixed','w61_decoder','cpg_style'):
            add('b',b,case)
        for b in ('candidate','clock'):
            for c in ('cpu_qp','mppi_mean','local','hybrid'):
                if c=='cpu_qp' and b=='clock':continue
                add('c',c,case,budget=b)
        for A,C in itertools.product(('frozen','response'),('cpu_qp','hybrid')):
            add('c',C,case,A=A)
    return rows


def ready():
    files=[COMMON/f'w62-c0-d80f11c159-{c}-e60.json' for c in ('a','b')]
    if not all(f.exists() for f in files):return 'waiting_common_E60'
    return 'ready' if all(json.loads(f.read_text())['stage_status']=='passed' for f in files) else 'blocked_common_E60'


def serve():
    rev=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','--short=10','HEAD'],text=True).strip()
    destination=BASE/f'matrix-{rev}'; destination.mkdir(exist_ok=True,parents=True)
    rows=cases();running={}
    while True:
        gate=ready()
        for key,(child,log) in list(running.items()):
            if child.poll() is not None:
                log.close()
                (destination/f'{key}.exit').write_text(str(child.returncode)+'\n')
                del running[key]
        pending=[r for r in rows if not (destination/(r['key']+'.exit')).exists() and r['key'] not in running]
        info=dict(runtime=str(ROOT),revision=rev,gate=gate,planned=len(rows),rows=rows,
            active=list(running),retired=len(rows)-len(running)-len(pending),
            deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
        tmp=destination/'queue.writing';tmp.write_text(json.dumps(info,indent=2)+'\n');tmp.replace(destination/'queue.json')
        if gate=='blocked_common_E60' or not (pending or running):break
        if gate=='ready':
            cap_file=LIVE_POOL/'capacity-target.json'
            cap=int(json.loads(cap_file.read_text()).get('target_width',8)) if cap_file.exists() else 8
            # The lease atomically selects shared CPU/RAM/GPU and slots. This only
            # limits the number of waiting child submissions, never running jobs.
            for row in pending[:max(0,min(cap,12)-len(running))]:
                key=row['key'];gpu=0 if row['lane']=='b' or row['method']=='cpu_qp' else 2600
                job=f'w62-motion-{rev}-{key}'
                cmd=[sys.executable,str(POOL),'--runtime',str(ROOT),'--job',job,'--slots','1','--cores','1',
                     '--ram-gib','3','--gpu-mib',str(gpu),'--scratch-gib','1','--',sys.executable,
                     'scripts/w62/motion/study.py','--out',str(destination/key),'--case',row['case'],
                     '--lane',row['lane'],'--method',row['method'],'--visibility',row['vis'],'--budget',row['budget'],
                     '--a-method',row['A'],'--d',row['D']]
                log=(destination/(key+'.log')).open('a')
                running[key]=(subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT),log)
        time.sleep(15)


if __name__=='__main__':serve()
