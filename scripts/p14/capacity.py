"""Small read-only job and host dashboard. No scheduler actions or changes to tickets."""
from pathlib import Path
from collections import Counter
import os,time,json,hashlib,fcntl,subprocess
from .memory_tree import now,BASE,OPS,POOL,put,read
from .common import check,sha
from p07.cache_pages import available
from p10.plan import PUB
SOURCES={'R':'037bd64859d0461c3fe74b9c5bb9dfa2ff1dabb6','T':'4c7b85cd07ea8b3b58cbc015a30b7ba95142a760','U':'8f8f702d400d0173ee001d5f98753c1b388ab907','V':'47f8bc179ec72692294efe820baa34405520e8ca'}
CG=Path('/sys/fs/cgroup')
D=OPS/'summary'
HOLD='20c7e60a61fe4a52ba21afe70f6702fbb5cb8b29e1d9230409280462e2e5310b'

def family(l,key):
    suffix=key.split('PX14'+l+'-',1)[1]
    if l=='T':return 'calibration-'+suffix[13:15] if suffix.startswith('control-size-') else ('timing' if suffix.startswith('control-time-') else suffix)
    if l=='V':return 'packet-reuse' if suffix.startswith('control-') else 'reuse-'+suffix
    if suffix.startswith('control-'):return 'science-'+suffix[8:10]
    return suffix.split('-')[0]

def host():
    usage={k:int(v)for k,v in (s.split()for s in (CG/'cpu.stat').read_text().splitlines())}
    cap,period=(CG/'cpu.max').read_text().split()
    return dict(monotonic=time.monotonic(),cpu_us=usage['usage_usec'],throttle_events=usage.get('nr_throttled',0),
                cpu_quota=int(cap)/int(period),ram_available_gib=available(),memory_events={
                    k:int(v)for k,v in (s.split() for s in (CG/'memory.events').read_text().splitlines())})

def report(previous=None):
    stamp=host()
    if previous is not None and previous['host']['monotonic']<stamp['monotonic']:
        y=previous['host']
        stamp['cpu_average']=round((stamp['cpu_us']-y['cpu_us'])/1.e6/(stamp['monotonic']-y['monotonic']),2)
    row={'at':now(),'host':stamp,'queues':{},'observations':{},'planned_01':96,'old_01':39}
    memory=row['observations']
    done_paths=39
    active=Counter()
    issued=[];r_ready=False;all_done=True
    for lane,rev in SOURCES.items():
        home=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'
        d=home/('P14'+lane)
        live=read(d/'latest.json')
        state=read(d/'status.json')
        check(state['source']==rev and live.get('source',rev)==rev,'status identity')
        if lane=='R':
            check(sha(d/'HOLD')==HOLD,'R reservation missing')
            owners=set(read(d/'HOLD')['sealed'])
            tasks={k:state['tasks'][k]for k in owners}
            check(len(tasks)==7,'R ownership')
            r_ready=all(t['stage']=='done' and t.get('assets') for t in tasks.values())
            all_done=all_done and r_ready
        else:
            tasks=state['tasks']; all_done=all_done and bool(live.get('finished'))
        space=d/'space.json'
        retired=read(space) if space.exists() else {}
        q=dict(source=rev,phase=live.get('phase'),at=live['at'],owned=len(tasks),counts=Counter(t['stage']for t in tasks.values()),
               published=live.get('published',0),awaiting_upload=live.get('awaiting_upload',0),
               issues=live.get('issues',{}),upload_issues=live.get('upload_issues',{}),
               recovered_bytes=retired.get('bytes',0),reclaim_issues=retired.get('issues',{}),wait=[],running=[])
        row['queues'][lane]=q
        for key,task in tasks.items():
            group=family(lane,key)
            if task['stage']=='done':
                if group=='science-01':done_paths+=task['physical']
                path=home/key/'memory.json'
                if path.is_file():
                    prof=read(path)
                    check(prof['job']==key and prof['source']==rev,'memory identity')
                    item=memory.setdefault(group,dict(completed=0,complete_payloads=0,peak_pss_kib=0,hwm_kib=0,
                         largest_sample_gap_s=0.,cuda_peak_allocated_bytes=0,cuda_peak_reserved_bytes=0))
                    item['completed']+=1
                    if prof['pss']>item['peak_pss_kib']:item.update(peak_pss_kib=prof['pss'],peak_job=key)
                    if task.get('physical')==read(home/key/'result.json')['positions']:item['complete_payloads']+=1
                    item['hwm_kib']=max(item['hwm_kib'],prof['worker_hwm'],prof['single_hwm'],prof['child_hwm'])
                    item['largest_sample_gap_s']=max(item['largest_sample_gap_s'],prof['gap'])
                    for action in ['allocated','reserved']:
                        field='cuda_peak_'+action+'_bytes'
                        item[field]=max(item[field],prof.get('cuda_'+action+'_bytes',0))
            if task['stage'] not in ('running','waiting','submitted'):continue
            f=POOL/(key+'.json')
            if not f.exists():continue
            j=read(f)
            check(j['runtime']==str(home.parents[1]),'wrong job owner')
            if j['state']=='running':
                active[lane]+=1
                q['running'].append(key)
            if j['state']=='waiting':
                resource=j.get('resource_sample')or {}
                q['wait'].append(dict(job=key,ram=j['demand']['ram_gib'],sample=j.get('sampled'),
                   ram_at_check=resource.get('available_ram_gib'),cores=resource.get('total_cpu_cores'),
                   startup_cores=resource.get('admission_startup_reserved_cores'),gpu_free=resource.get('free_gpu_mib')))
    row.update(running_by_lane=active,simultaneous=sum(active.values()),done_01=done_paths,all_closed=all_done,
               high_water=max(sum(active.values()),(previous or {}).get('high_water',0)))
    prior=OPS/'measure/latest.json'
    if prior.exists():row['mid_run_R']=read(prior)['jobs']
    row['old_fully_published']=r_ready
    return row

def main():
    D.mkdir(exist_ok=True)
    with (D/'writer.lock').open('a')as stream:
        fcntl.flock(stream,fcntl.LOCK_NB|fcntl.LOCK_EX)
        f=D/'live.json'
        previous=read(f)if f.is_file()else None
        while True:
            row=report(previous)
            put(f,row)
            previous=row
            if row['old_fully_published'] and not (OPS/'R-superseded.json').exists():
                put(OPS/'R-superseded.json',dict(at=now(),read_only=True,source=SOURCES['R'],count=7))
            brief=dict(at=row['at'],ram=row['host']['ram_available_gib'],cpu=row['host'].get('cpu_average'),
                 lanes=row['running_by_lane'],active=row['simultaneous'],watermark=row['high_water'],
                 complete01=row['done_01'],published=sum(v['published'] for v in row['queues'].values()))
            with (D/'capacity.jsonl').open('a')as g:print(json.dumps(brief),file=g)
            if row['all_closed']:return
            time.sleep(20)
if __name__=='__main__':main()
