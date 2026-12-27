"""Read only the registered D57 motion graphs and their exact W61 and P04 records."""
from .common import BASE, POOL, PUB, read, check, put, sha, now
from .motion_export import OUT, SOURCES, write
from p08.v3_barrier import verify_publication
import importlib, datetime, collections, subprocess, shutil, argparse, json


def unbounded(row):
    check(row.get('deadline','missing')is None and row.get('wall_deadline_enabled')is False and
          row.get('kill_on_conversation_end')is False,'wall condition')


def seconds(ts):return int(datetime.datetime.fromisoformat(ts).timestamp())


def simultaneous(intervals):
    # Start and end timestamps are truncated to seconds. Erode the left end by a full second.
    stamps=collections.Counter()
    for a,b in intervals:
        if b>a+1:stamps[a+1]+=1;stamps[b]-=1
    n=0;peak=0;at=None;last=None;seconds_by_load=collections.Counter()
    for u,k in sorted(stamps.items()):
        if last is not None and n>0:seconds_by_load[n]+=u-last
        n+=k;last=u
        if n>peak:peak=n;at=u
    check(n==0,'unclosed intervals')
    return dict(peak_lower_bound=peak,first_peak=datetime.datetime.fromtimestamp(
      at,datetime.timezone(datetime.timedelta(hours=8))).isoformat()if at else None,
      seconds_by_workers={str(k):v for k,v in sorted(seconds_by_load.items())},
      at_least_six_s=sum(v for k,v in seconds_by_load.items()if k>=6))


def panes():
    lines=subprocess.check_output(['tmux','list-panes','-a','-F',
        '#{session_name}|#{window_name}|#{pane_dead}|#{pane_current_command}'],text=True)
    sessions=collections.defaultdict(set)
    for row in lines.splitlines():
        parts=row.split('|')
        if len(parts)==4 and parts[2]=='0':sessions[parts[0]].add(parts[1])
    return sessions


def snapshot():
    instant=now();limits=seconds(instant);sessions=panes()
    cases=set();assets=set();outputs=[];spans=[];gpu=[];findings=[];references=[]
    for lane,rev in SOURCES.items():
        mod=importlib.import_module('p14.'+lane)
        jobs,h=mod.load()
        root=BASE/('MCP-RL-p04-'+rev[:12])
        work=root/'work/p04';area=work/mod.LABEL
        boundary=read(area/'boundary.json');st=read(area/'status.json')
        current=read(area/'latest.json')
        for c in (st,boundary,read(mod.REG)):unbounded(c)
        check(boundary['source']==rev==st['source']==current['source'] and
             h==st['registry']==boundary['registry'] and set(st['tasks'])==set(jobs),'graph identity')
        check(not (set(jobs)&cases)and all(k.startswith(mod.PREFIX)for k in jobs),'repeated ticket')
        cases.update(jobs)
        check(subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()==rev,'revision')
        status=collections.Counter(r['stage']for r in st['tasks'].values())
        pending=0;published=0;released=0;posted_error=0;results=0;gpu_jobs=0;gpu_done=0;physical=0
        widths=[];queue=[];nwaiting=0;nrunning=0;no_slot=0
        for k,row in st['tasks'].items():
            spec=jobs[k];is_gpu=bool(spec['cost'][2]);gpu_jobs+=int(is_gpu)
            check(row['stage']in ['new','waiting','running','done','not_selected','error','blocked','submitted'],
                  'unknown stage')
            if row['stage']in ['new','not_selected','blocked']:continue
            path=POOL/(k+'.json')
            if not path.is_file():
                check(row['stage']=='submitted','ticket missing after submission')
                no_slot+=1;continue
            t=read(path);unbounded(t)
            check(t['job']==k and str(root)==t['runtime'],'job identity')
            check(bool(t['demand']['gpu_mib'])==is_gpu,'GPU schedule disagreement')
            if t['state']=='waiting':
                nwaiting+=1;queue.append(max(0,limits-seconds(t['registered'])))
            if t['state']=='running':nrunning+=1
            if t.get('started'):
                span=seconds(t['started']),min(seconds(t['ended']) if t.get('ended')else limits,limits)
                spans.append(span);widths.append(span)
                if is_gpu:gpu.append(span)
            if row['stage']not in ('done','error'):continue
            proof=read(area/'accepted'/path.name);out=work/k/'result.json'
            result=read(out)
            check(result['id']==proof['id']==k and proof['source']==result['source']==rev and
                proof['result']==row['result']==sha(out)and row['lease']==proof['lease']==sha(path),'local accept')
            check(t['state']=='ended'and t['exit_code']==0 and bool(result['blocked'])==(row['stage']=='error'),'ending')
            if row['stage']=='done':
                check(result['digest']==sha(work/k/'data.json'),'primary record')
                count=result.get('physical',0)
                check(count==row.get('physical',0) and 0<=count<=spec['positions'],'positions')
                physical+=count;gpu_done+=int(is_gpu)
            results+=1
            if row.get('assets'):
                ids=verify_publication(k,rev,row['lease'])
                check(ids==row['assets'] and not assets.intersection(ids),'publication identity')
                assets.update(ids);published+=1
                posted_error+=int(row['stage']=='error')
                released+=sum(a['size']for a in read(PUB/'complete'/path.name)['assets'])
            else:pending+=row['output_bytes']
        check(results==status['done']+status['error'],'denominator')
        verified=OUT/'receipts'/(lane+'.json')
        if verified.is_file():
            proof=read(verified)
            check(proof['source']==rev and st['finished'] and proof['signed_jobs']==published and
                  proof['bytes']==released and len(proof['technical_failure_receipts'])==posted_error,'remote closeout')
            references.append(lane)
        session='p14-'+lane
        if not st['finished']:
            needed={'controller','collection','storage'}-sessions[session]
            if needed:findings.append([lane,'missing tmux',sorted(needed)])
        else:
            check(read(area/'complete.json')['results']==sha(area/'status.json'),'final snapshot')
        if current['holds']:findings.append([lane,'hold'])
        if (status['error']or status['blocked']) and lane!='k5':findings.append([lane,'technical review'])
        if lane=='k5':check(status['error']==status['blocked']==1,'K5 history')
        outputs.append(dict(lane=lane,at=st['at'],source=rev,registry=h,phase=current['phase'],finished=st['finished'],
            tmux_windows=len(sessions[session]),jobs=len(jobs),success=status['done'],error=status['error'],
            blocked=status['blocked'],skipped=status['not_selected'],new=status['new'],running=nrunning,
            queued=nwaiting,issued=status['submitted']+status['waiting']+status['running'],
            registered_positions=sum(r['positions']for r in jobs.values()),physical=physical,gpu_fits=gpu_jobs,
            gpu_fits_done=gpu_done,published=published,posted_technical=posted_error,released_bytes=released,
            awaiting=results-published,pending_bytes=pending,remote_checked=verified.is_file(),
            upload_alerts=len(current['upload_issues']),longest_wait_s=max(queue,default=0),
            measured_worker_min_peak=simultaneous(widths)['peak_lower_bound']))
    if 'p04-delivery'not in sessions:findings.append(['P04','uploader not present'])
    totals={k:sum(q[k]for q in outputs)for k in [
      'jobs','success','error','blocked','skipped','new','running','queued','issued','registered_positions',
      'physical','gpu_fits','gpu_fits_done','published','posted_technical','released_bytes','awaiting','pending_bytes','upload_alerts']}
    check(totals['jobs']==sum(totals[k]for k in ['success','error','blocked','skipped','new','issued']),'grand total')
    check(totals['published']+totals['awaiting']==totals['success']+totals['error'],'issued outcomes')
    return dict(started=instant,ended=now(),lanes=len(outputs),totals=totals,assets=len(assets),
       full_release_audits=references,controllers_expected=sum(not row['finished']for row in outputs),
       signed_closure_with_original_error='k5',workers=simultaneous(spans),
       gpu_workers=simultaneous(gpu),active_jobs_at_read=sum(row['running']for row in outputs),
       free_GiB=round(shutil.disk_usage(BASE).free/2**30,2),observations=findings,no_wall_cutoffs=True,
       scope='Per-lane snapshots, not atomically simultaneous. Release proofs are local records except for the named full audits.',
       table=outputs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true',help='Write a report under the current motion results only.')
    parser.add_argument('--json',action='store_true',help='Print all individual rows.')
    args=parser.parse_args()
    r=snapshot();summary={k:v for k,v in r.items()if k!='table'}
    if args.write:
        write('audit/lanes.csv',r['table']);put(OUT/'audit/summary.json',summary)
    print(json.dumps(r if args.json else summary,ensure_ascii=False,indent=1))


if __name__=='__main__':main()
