"""Account for each released P14 task once. Historical per-lane certificates are immutable."""
from .common import *
from .report_round import DEST,save_csv,write
import collections,datetime as dt
from pathlib import Path
import csv,sys
AUD=DEST.parent/'audit-20261226'
def census(published=False):
    assets=set();jobs=set();stamps=[];allrows=[];by=[];elements=[]
    for path in sorted(AUD.glob('*.json')):
        d=read(path)
        if 'streams_verified'not in d:continue
        root=BASE/('MCP-RL-p04-'+d['source'][:12])/'work/p04'
        f=root/d['lane']
        state=read(f/'status.json');meta=read(f/'boundary.json');tasks=state['tasks']
        check(meta['source']==state['source']==d['source'] and not meta['wall_deadline_enabled']and not meta['kill_on_conversation_end'] and meta['deadline']is None,'registration '+d['lane'])
        check(state['finished']or(d['lane']=='P14P'and read(f/'latest.json')['phase']=='hold'),'unsettled owner')
        artifacts=list(csv.DictReader(path.with_suffix('.csv').open()))
        mapped=collections.defaultdict(list)
        for a in artifacts:
            check(int(a['id'])not in assets,'duplicate asset ID')
            assets.add(int(a['id']));mapped[a['job']].append(int(a['id']))
        check(len(artifacts)==d['assets']==d['streams_verified']and len(mapped)==d['signed_jobs'],'certified volumes')
        ledger=[];bad=[]
        for k,ids in mapped.items():
            t=tasks[k];stamp=POOL/(k+'.json');r=root/k/'result.json'
            check(k not in jobs and t['lease']==sha(stamp)and t['result']==sha(r)and t['assets']==ids,'identity')
            jobs.add(k)
            lease=read(stamp);result=read(r)
            check(lease['state']=='ended'and not lease['wall_deadline_enabled']and not lease['kill_on_conversation_end']
                and lease['deadline']is None and lease['exit_code']==0 and result['source']==d['source'],'closed lease')
            if result['blocked']:bad.append(k)
            elif (root/k/'data.json').is_file():check(result['digest']==sha(root/k/'data.json'),'payload digest '+k)
            work=result['physical'] or 0
            started=dt.datetime.fromisoformat(lease['started'])
            ended=dt.datetime.fromisoformat(lease['ended'])
            profile=root/k/'memory.json'
            mem=read(profile)if profile.is_file()else {}
            peak=mem.get('cuda_allocated_bytes',0)or 0
            kind=result['group']
            row=dict(lane=d['lane'],job=k,status=t['stage'],result=result['status'],kind=kind,
                    signed_physics=work,unreported_Z3_attempts=33 if d['lane']=='P14Z3'else 0,release_ids=','.join(map(str,ids)),
                    lease_sha256=t['lease'],result_sha256=t['result'],started=lease['started'],ended=lease['ended'],
                    summed_worker_seconds=result.get('wall_s'),device_reserved_mib=lease['demand']['gpu_mib'],cuda_tensor_peak=peak)
            allrows.append(row);ledger.append(row)
            for instant,sign in [(started,1),(ended,-1)]:stamps.append((instant,sign,kind,k,peak))
        check(sorted(bad)==sorted(d['technical_failure_receipts']),'fault history')
        by.append(dict(lane=d['lane'],source=d['source'],release=d['release'],tickets=len(ledger),technical_errors=len(bad),
            signed_physics=sum(a['signed_physics']for a in ledger),assets=len(artifacts),bytes=d['bytes'],
            unreported_Z3_attempts=sum(a['unreported_Z3_attempts']for a in ledger),not_selected=sum(t['stage']=='not_selected' for t in tasks.values()),
            fit_jobs=sum(a['kind']=='fit'and a['status']=='done'for a in ledger),started=min(r['started']for r in ledger),ended=max(r['ended']for r in ledger)))
    live={};peaks={k:dict(level=0) for k in ('p14_jobs','motion_or_entry','fitting','cuda_tensor_users')}
    # End first on ties. Timestamps have 1 s resolution. Exclude sub-second twins.
    span={r['job']for r in allrows if r['ended']>r['started']}
    for instant,sign,kind,k,peak in sorted(stamps):
        if k not in span:continue
        if sign==1:live[k]=(kind,peak)
        else:del live[k]
        for label,test in [('p14_jobs',lambda a:True),('motion_or_entry',lambda a:a[0]in ('control','entry')),
          ('fitting',lambda a:a[0]=='fit'),('cuda_tensor_users',lambda a:a[1]>0)]:
            keys=sorted(k for k,a in live.items()if test(a))
            if len(keys)>peaks[label]['level']:peaks[label]=dict(level=len(keys),at=instant.isoformat(),jobs=keys)
    totals={k:sum(v[k]for v in by) for k in ('tickets','technical_errors','signed_physics','assets','bytes','unreported_Z3_attempts','not_selected','fit_jobs')}
    totals.update(lanes=len(by),peaks=peaks,first=min(v['started']for v in by),last=max(v['ended']for v in by),
         audio_or_video_media_counted=False,unbounded_walltime=True,unit='measured registered positions incl. native entries, locators, identity replays, movement, grid and forced-command diagnostics. Not independent successes or training episodes.')
    if published:
        save_csv(AUD/'batches.csv',sorted(by,key=lambda r:r['started']))
        save_csv(AUD/'tickets.csv',sorted(allrows,key=lambda r:r['started']))
        write(AUD/'totals.json',totals)
    print({k:v for k,v in totals.items()if k not in ('peaks','unit')},{k:v['level']for k,v in peaks.items()})
    return totals
if __name__=='__main__':census('--save'in sys.argv)
