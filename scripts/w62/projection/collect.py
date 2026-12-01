"""Incrementally consume only naturally closed measured training/development forks."""
import argparse
import fcntl
import time
from common import FROOT,WORK,read,write
from extract import process


def main(once):
    (WORK/'manifests').mkdir(parents=True,exist_ok=True)
    wake=WORK/'collection.json'
    with (WORK/'extract.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            jobs=[]
            for p in FROOT.glob('*/*/*/outcome.json'):
                if p.parent.name.startswith(('train-','development-')):
                    o=read(p)
                    if o.get('status')=='complete':
                        jobs.append((o['index'],o.get('case',''),o['seed'],o['arm'],p))
            for _,_,_,_,p in sorted(jobs):
                name=str(p.parent.relative_to(FROOT)).replace('/','--')
                entry=WORK/'manifests'/(name+'.json')
                if entry.exists():continue
                start=time.perf_counter();record=process(p)
                if record is None:continue
                record['extraction_wall_s']=time.perf_counter()-start
                write(entry,record)
                write(wake,dict(last=name,physical_forks=len(list((WORK/'manifests').glob('*.json'))),
                                latest_extract_s=record['extraction_wall_s']))
                print(name,record.get('sampled'),record.get('common_state'),flush=True)
            if once or (FROOT/'dispatch-complete.json').is_file():break
            time.sleep(20)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');main(p.parse_args().once)
