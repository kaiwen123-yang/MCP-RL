"""Observe live physical leases and their already published call markers without signalling a worker."""
import argparse
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[3]
POOL=Path('/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool')
CG=Path('/sys/fs/cgroup')
OUTPUT=ROOT/'work/w62/control-performance/live-resource-window.json'
MARK=struct.Struct('<Qdd40sQ')
GIB=1024**3

def text(path):return path.read_text()
def read(path):return json.loads(text(path))
def at():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def write(path,d):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(path)

def stats(pid):
    p=Path('/proc')/str(pid)
    try:
        stat=text(p/'stat').rsplit(')',1)[1].split();io=dict(l.split(': ') for l in text(p/'io').splitlines())
        rss=int(text(p/'statm').split()[1])*os.sysconf('SC_PAGE_SIZE')
        return dict(ticks=int(stat[11])+int(stat[12]),birth=stat[19],rss=rss,
                    written=int(io['write_bytes']),read=int(io['read_bytes']),characters_written=int(io['wchar']))
    except (OSError,ValueError,IndexError):return None

def descendants(pid):
    live=[int(pid)];seen=set(live)
    for p in live:
        for task in (Path('/proc')/str(p)/'task').glob('[0-9]*'):
            try:sons=[int(s) for s in text(task/'children').split()]
            except OSError:continue
            for q in sons:
                if q not in seen:live.append(q);seen.add(q)
    return live

def markers(pids):
    items={}
    for pid in pids:
        for fd in (Path('/proc')/str(pid)/'fd').glob('[0-9]*'):
            try:path=os.readlink(fd)
            except OSError:continue
            if path.endswith('r60-current-call.bin') and Path(path).is_file():items[path]=pid
    return items

def family(name):
    if name.startswith('w62-f16-'):return 'F branches'
    if name.startswith('w62-d-'):return 'D original'
    if '-streams-' in name:return 'E training collectors'
    if '-curve-' in name:return 'E curves'
    if '-final-' in name:return 'E frozen qualification/mechanism'
    return name.split('-')[1]

def gpu():
    data=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu,utilization.memory,utilization.encoder,power.draw','--format=csv,noheader,nounits'],text=True)
    return list(map(float,data.strip().split(',')))

def cgroup():
    cpu=dict(l.split() for l in text(CG/'cpu.stat').splitlines())
    mem=dict(l.split() for l in text(CG/'memory.stat').splitlines())
    io=text(CG/'io.pressure').splitlines()[0].split()[1].split('=')[1]
    return dict(cpu_us=int(cpu['usage_usec']),memory_free_including_inactive_file_GiB=(int(text(CG/'memory.max'))-int(text(CG/'memory.current'))+int(mem['inactive_file']))/GIB,
                scratch_free_GiB=shutil.disk_usage(POOL).free/GIB,io_psi_avg10=float(io))

def compute(seconds):
    jobs={}
    running=sorted((POOL/'jobs').glob('w62*.json'))
    for p in running:
        d=read(p)
        if d['state']=='running':
            pids=descendants(d['pid']); procs={i:stats(i) for i in pids}
            jobs[d['job']]=dict(family=family(d['job']),slots=d['slots'],pid=d['pid'],declared=d['demand'],procs={i:v for i,v in procs.items() if v},
                                marks=markers(pids),samples=Counter(),clocks={})
    first=at();resources=[];gpus=[];begin=time.monotonic();next_system=begin
    for t in range(round(seconds/.1)):
        now=time.monotonic()
        if now>=next_system:
            resources.append((now-begin,cgroup()));gpus.append(gpu());next_system=now+2
        for name,j in jobs.items():
            for path,pid in j['marks'].items():
                try:
                    a,physical,wall,call,b=MARK.unpack(Path(path).read_bytes())
                except (OSError,struct.error):continue
                if a!=b:continue
                c=j['clocks'].setdefault(path,[physical,physical,a,a]);c[1]=physical;c[3]=a
                j['samples'][call.decode(errors='replace').rstrip('\0')]+=1
        time.sleep(max(.0,begin+(t+1)*.1-time.monotonic()))
    end=time.monotonic();resources.append((end-begin,cgroup()));elapsed=end-begin
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    vram={int(l.split(',')[0]):int(l.split(',')[1]) for l in apps.splitlines() if l.strip()}
    for name,j in jobs.items():
        old=j.pop('procs');j.pop('marks');fresh={i:stats(i) for i in old};ids=[i for i in old if fresh[i] and fresh[i]['birth']==old[i]['birth']]
        j['same_pids']=ids
        j['mean_CPU_cores']=sum(fresh[i]['ticks']-old[i]['ticks'] for i in ids)/os.sysconf('SC_CLK_TCK')/elapsed
        j['RSS_GiB_end_sum_including_shared_mappings']=sum(fresh[i]['rss'] for i in ids)/GIB
        j['VRAM_MiB_end_from_nvidia_smi']=sum(vram.get(i,0) for i in ids)
        for k in ('written','read','characters_written'):
            j[k+'_bytes_per_s']=sum(fresh[i][k]-old[i][k] for i in ids)/elapsed
        valid=[(b-a) for a,b,s,t in j['clocks'].values() if t>s]
        j['observed_marker_sim_s_per_wall_s']=sum(valid)/elapsed if valid else None
    return dict(start=first,end=at(),elapsed_wall_s=elapsed,physical_substeps_added=0,production_jobs=jobs,
        global_CPU_cores=(resources[-1][1]['cpu_us']-resources[0][1]['cpu_us'])/1e6/elapsed,
        global_resources=resources,gpu_samples_fields=['memory_used_MiB','free_MiB','SM_percent','memory_util_percent','encoder_percent','W'],gpu_samples=gpus,
        note='Each existing project slot is counted once. RSS sums may double-count shared pages. Marker labels are last-published call locations, not exclusive profiler spans. Children created after entry or leaving before the second census are excluded from per-process CPU/IO; cgroup covers them.')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--sampling-window-s',type=float,default=45);a.add_argument('--out',type=Path,default=OUTPUT)
    args=a.parse_args();write(args.out,compute(args.sampling_window_s))
