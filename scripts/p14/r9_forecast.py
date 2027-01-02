"""One-shot R9 resource projection. Read-only, no tracking service and no timers."""
from .common import *
from . import r9 as p
from datetime import datetime as DT,timedelta
from collections import defaultdict
import csv,heapq,statistics,random
import numpy as np
REV='c22acddabdc78aec2a058d6027679e743298bca4'
def history():
    base=ROOT/'docs/research/20261231-q8'
    def table(k):
        with (base/(k+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    vol={r['job']:int(r['size'])/2**20 for r in table('receipts')}
    hist=defaultdict(list)
    for r in table('jobs'):
        tag=r['tag'];size=vol[r['job']];sec=float(r['wall']);n=int(r['physical'])
        if tag in ('entry','fit'):hist[tag].append((sec,size));continue
        if tag not in ('long','danger','validation','clock','probe','stress','cross'):continue
        arg=r['job'].split('-')
        i=int(arg[5]);c=int(arg[6][-1]) if tag=='cross'else None
        d=p.q8.sim.mission(i,p.q8.sim.long_route(i),c)[0]
        if tag in ('clock','probe') and not p.q8.sim.long_route(i):continue
        if tag=='validation':tag='danger'
        acquired=int(tag!='cross')
        if n<=acquired:continue
        key=(tag,d['layout'],d['speed'])
        hist[key].append(((sec-27*acquired)/(n-acquired),max(1.,size-18*acquired)/(n-acquired)))
    return hist

def profile(rows,h):
    prof={}
    for k,r in rows.items():
        tag,*a=r['args']
        if tag=='entry':vals=h['entry']
        elif tag=='fit':vals=[(x*1.15,y) for x,y in h['fit']]
        elif tag not in p.sim.BLOCKS:vals=[(12 if tag in ('report','summary')else 5,1)]
        else:
            i=a[0];c=a[1] if len(a)>1 else None
            d=p.sim.mission(i,tag!='probe',0 if tag=='joint' else c)[0]
            route={'tree':'danger','validation':'danger','probe':'probe','joint':'cross',
                   'mirror':'cross','clock':'clock','rescue':'cross','retain':'long'}[tag]
            if d['speed']==1.2:route='stress'
            acq=int(tag not in p.sim.SHARED)
            n=r['positions']-acq
            near=h[route,d['layout'],d['speed']]
            if tag=='mirror':near=h['cross','lane_1.1',.9]+h['cross','tile_0.36',.9]
            if tag=='probe':near=h['probe','lane_1.1',.9]
            if route=='stress':near=[(s*12/7.2,y*12/7.2)for s,y in near]
            check(near,'timing cohort '+k)
            vals=[(27*acq+n*max(.5,x),18*acq+n*(y+.19)) for x,y in near]
        prof[k]=vals
    return prof

def project():
    rows,seal=p.load()
    w=p.ct.root(REV);d=w/p.LABEL
    doc=read(d/'status.json');tasks=doc['tasks']
    live=read(d/'latest.json')
    check(doc['registry']==seal and doc['source']==REV and set(tasks)==set(rows),'version')
    if doc['finished'] and live['phase']=='complete' and (d/'complete.json').is_file():
        sealed=read(d/'complete.json')
        check(sealed['source']==live['source']==REV and sealed['registry']==live['registry']==seal
              and sealed['results']==sha(d/'status.json') and sealed['phase']=='complete'
              and sealed['finished'] and sealed['awaiting_upload']==0 and not sealed['issues']
              and not sealed['upload_issues'] and not sealed['active']
              and all(v['stage'] in ('done','not_selected') for v in tasks.values())
              and sum(bool(v.get('assets')) for v in tasks.values())==sealed['published']
              ==sum(v['stage']=='done' for v in tasks.values()),'completion receipt')
        return dict(status='complete',as_of=sealed['at'],source=REV,counts=sealed['counts'],
                    last_finish=max(v['ended'] for v in tasks.values() if v['stage']=='done'),
                    published=sealed['published'],positions=sealed['physics_positions'],
                    forecasts=[],time_origin='actual')
    hist=history();prof=profile(rows,hist)
    t0=DT.fromisoformat(doc['at'])
    times=defaultdict(list);seen={};rates=defaultdict(list)
    def tag(k):return rows[k]['args'][0]
    for k,t in tasks.items():
        if t['stage']=='done':
            r=read(w/k/'result.json');wall=r['wall_s'];expected=statistics.mean(x for x,y in prof[k])
            times[tag(k)].append(wall);seen[k]=(t.get('bytes',t['output_bytes'])/2**20)
            if rows[k]['kind']=='control':rates[tag(k)].append(wall/max(1,expected))
    # A separate estimate of realized publication throughput, including idle time.
    receipts=[a for k in seen if tasks[k].get('assets') for a in read(PUB/'complete'/(k+'.json'))['assets']]
    seconds=(t0-min(DT.fromisoformat(a['at'])for a in receipts)).total_seconds()if receipts else 0.
    throughput=sum(a['size']for a in receipts)/2**20/max(1,seconds)
    report=dict(runs_per_case=60,sampling_seed=91231,observed_release_MiBs=round(throughput,3),source=REV,as_of=doc['at'],counts=live['counts'],published=live['published'],
        positions=live['physics_positions'],holds=live['holds'],free_GiB=live['free_gib'],issues=live['issues'],
        medians={k:[len(v),round(statistics.median(v),2)] for k,v in times.items()},
        assumed_seconds_ratio={},forecasts=[])
    from .r9_progress import status_detail,annotate_eta
    detail=status_detail(tasks,rows,live,DT.now().astimezone(),(POOL.parent/'P13-HOLD').exists())
    paused=annotate_eta(report,detail)
    # Include a separate denominator for the post-wait span, which has no
    # historical overnight idle time. Completed publication speed includes
    # API listing, retry and queue costs, not just transmission time.
    batch={k for k,t in tasks.items() if t.get('issued','') >= '2027-01-01T21:59:55+08:00'}
    if batch:
        finals=[tasks[k] for k in batch if tasks[k]['stage']=='done']
        acks=[v for v in finals if v.get('assets')]
        t1=min((DT.fromisoformat(v['ended']) for v in finals), default=t0)
        dt=max(1.,(t0-t1).total_seconds())
        report['post_wait']=dict(begins=min(tasks[k]['issued'] for k in batch),
             issued=len(batch),done=len(finals),signed=len(acks),
             MiB=sum(v['bytes']for v in acks)/2**20,
             effective_MiBs=round(sum(v['bytes']for v in acks)/2**20/dt,3) if acks else None,
             seconds_since_first_completion=round(dt))
    report['unreleased_MiB']=round(sum(v for k,v in seen.items() if not tasks[k].get('assets')),2)
    for k,v in rates.items():
        # Shrink sparse, biased early completions toward the Q8 reference.
        report['assumed_seconds_ratio'][k]=round(min(1.70,max(.80,(sum(v)+12)/(len(v)+12))),3)
    passed={}
    for decision in (p.PILOT,p.GATE):
        if tasks[decision]['stage']=='done':passed[decision]=read(w/decision/'data.json')['enabled']
    active={k:max(0.,(t0-DT.fromisoformat(v['started'])).total_seconds())for k,v in tasks.items()
            if v['stage']=='running'and v.get('started')}
    closed={k for k,v in tasks.items()if v['stage']in ('done','not_selected')}
    if live.get('holds')or live.get('upload_issues'):
        report.update(holds=live.get('holds'),pending_upload_issues=live.get('upload_issues'),
                      assumption='Projections assume admission and publication resume. Check the live queue before using them.')
    check(not any(v['stage']in ('error','blocked')for v in tasks.values()),'blocked graph needs diagnosis before ETA')
    order={k:p.priority(r)for k,r in rows.items()}
    if not(set(rows)-closed):
        report['status']='compute complete; consult the current publication receipts'
        return report
    for choice in ['train','skip_fit','pilot_only']:
        full=choice!='pilot_only';train=choice=='train'
        if passed.get(p.PILOT,full)!=full or passed.get(p.GATE,train)!=train:continue
        skip=set()if full else {p.key(i)for i in p.EXPAND}
        if not train:skip.update(p.fits())
        waiting=set(rows)-skip-closed
        needed={k:set(rows[k]['needs'])&waiting for k in waiting}
        if p.GATE in waiting:needed[p.GATE].update({p.key(i)for i in p.EXPAND}&waiting)
        if p.FREEZE in waiting:needed[p.FREEZE].update(set(p.fits())&waiting)
        follow=defaultdict(list)
        for k in waiting:
            for n in needed[k]:follow[n].append(k)
        factors={}
        for k in waiting:
            a=tag(k)
            v=report['assumed_seconds_ratio'].get(a,1.)
            if not train and a in p.sim.MAIN:v*=10/17
            factors[k]=v
        # CPU slots here are effective concurrent workers, distinct from the admission ceiling.
        for slots,mult,mbps in [(14,1.,4.3),(12,1.04,3.6),(10,1.06,3.3),(8,1.10,3.0),(7,1.10,2.5),(5,1.15,2.7),(10,1.06,2.),(8,1.1,1.6),(3,1.22,2.7),(10,1.06,1.),(10,1.06,.5),(10,1.06,.1)]:
            samples=[];rand=random.Random(91231)
            for _ in range(60):
                count={k:len(v) for k,v in needed.items()}
                avail=[(0 if k in active else 1,order[k],k) for k in sorted(count) if not count[k]]
                heapq.heapify(avail)
                clock=0.;next_launch=0.;events=[];busy_gpu=0;busy_cpu=0
                upl=sum(v for k,v in seen.items()if not tasks[k].get('assets'))/mbps
                total=0.;timing={}
                fits_remaining=sum(tag(k)=='fit' for k in waiting)
                while avail or events:
                    # Do not predict unrestricted compute through a full publication queue.
                    if avail and (upl-clock)*mbps>24*1024:
                        next_launch=max(next_launch,upl-23.8*1024/mbps)
                    if avail and clock>=next_launch and (busy_cpu<slots or (fits_remaining and busy_gpu<3)):
                        tmp=[];found=None
                        while avail:
                            item=heapq.heappop(avail);job=item[2]
                            isgpu=rows[job]['cost'][2]>0
                            if (isgpu and busy_gpu<3)or(not isgpu and busy_cpu<slots):
                                found=job;break
                            tmp.append(item)
                        for it in tmp:heapq.heappush(avail,it)
                        if found is not None:
                            k=found
                            if isgpu:fits_remaining-=1
                            sec,size=rand.choice(prof[k])
                            scale=factors[k]
                            if not train and tag(k)in p.sim.MAIN:size*=10/17
                            duration=max(4.,sec*scale*mult-active.get(k,0.))
                            if k not in active:next_launch=clock+3.3
                            total+=size
                            heapq.heappush(events,(clock+duration+(24 if isgpu else 10),k,size,isgpu))
                            busy_cpu+=int(not isgpu);busy_gpu+=int(isgpu)
                            continue
                    if avail and next_launch>clock and (not events or next_launch<events[0][0]):
                        clock=next_launch;continue
                    check(events,'blocked projection')
                    clock,k,size,isgpu=heapq.heappop(events)
                    busy_cpu-=int(not isgpu);busy_gpu-=int(isgpu)
                    if k in (p.GATE,p.FREEZE,p.PILOT,p.CHECK):timing[k]=clock
                    upl=max(upl,clock)+size/mbps+1.1
                    for follower in follow[k]:
                        count[follower]-=1
                        if not count[follower]:heapq.heappush(avail,(1,order[follower],follower))
                samples.append([clock,upl,total/1024,*[timing.get(k,0)for k in (p.PILOT,p.GATE,p.FREEZE,p.CHECK)]])
            arr=np.asarray(samples);mid=np.median(arr,0)
            space_gap=round(max(0.,p.FREE_GIB+float(mid[2])-live['free_gib']),1)
            def stamp(s):
                if s<=0 or paused or space_gap>0:return None
                return (t0+timedelta(seconds=float(s))).isoformat(timespec='minutes')
            report['forecasts'].append(dict(case=choice,workers=slots,scale=mult,upload_MiBs=mbps,
              compute=stamp(mid[0]),signed=stamp(mid[1]),remaining_GiB=round(float(mid[2]),1),
              compute_minutes=round(float(mid[0])/60),signed_minutes=round(float(mid[1])/60),
              conditional_minutes_range=[round(float(v)/60) for v in np.percentile(arr[:,1],[10,90])],
              projected_space_gap_GiB=space_gap,requires_space_margin=space_gap>0,
              pilot=stamp(mid[3]),gate=stamp(mid[4]),freeze=stamp(mid[5]),validate=stamp(mid[6]),
              conditional_signed_range=[stamp(v)for v in np.percentile(arr[:,1],[10,90])]))
    if not paused and any(r.get('requires_space_margin') for r in report['forecasts']):
        report['assumption']='Durations exclude further capacity waits. Absolute estimates suppressed where projected output would cross the floor.'
    return report
if __name__=='__main__':print(json.dumps(project(),indent=1,ensure_ascii=False))
