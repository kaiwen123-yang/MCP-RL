"""Separate all-lift physical audit, including ID-matched contact after the second lift.
The first two events reproduce the locked P04 timing rule. Height bands are diagnostic only.
"""
from p05.common import *
import numpy as np,csv
LEGS=('FL','FR','RL','RR')
NAMES=[c+'-'+a for a in ('ppo_pd9_prep','ppo_student_prep') for c in ('short_brake','hidden_hold')]
def confirm(v):
    if len(v)<201:return None
    bad=np.cumsum(np.r_[0,~v])
    hit=np.flatnonzero(bad[201:]==bad[:-201])
    return None if not len(hit)else int(hit[0])+200
def case(i):
    job=f'P04-dev-XDR-{i:02d}';j=read(POOL/(job+'.json'))
    d=Path(j['runtime'])/'work/p04'/job
    check(j['state']=='ended' and j['exit_code']==0 and d.parents[2].name=='MCP-RL-p04-2acbe84bb84e','XDR identity')
    r=read(d/'result.json');check(not r['blocked'] and len(r['rows'])+r['unissued']==4,'unresolved handoff')
    rows=[];markers=[];series=[]
    for key in NAMES:
        a=dict(parent=i,branch=key,tier=r['spec']['domain']['tier'],registered=key in r['rows'],
               source_sha=sha(d/'result.json'))
        if key not in r['rows']:
            a.update(reason=r.get('failure_class')or 'unissued');rows.append(a);continue
        q=r['rows'][key];p=d/key
        a.update(reason=q['failure_class'],success=q['success'],completed=q['completed'])
        check(sha(p/'signals.npz')==q['clock_sha256'] and sha(d/'parent.json')==q['parent_sha256'],'clock identity')
        with np.load(p/'signals.npz',allow_pickle=False)as f:tr=f['trace'];raw=f['raw_fz']
        n=len(tr);o,b=q['window'];rel=b-o;mass=read(d/'parent.json')['mass']
        check(np.array_equal(tr[:,0],np.arange(n)+o),'source clock')
        rec=read(p/'result.json');a.update(signal_sha=q['clock_sha256'],ticks=n,physical_points=len(raw))
        touch={e['target_event_id']:e for e in rec['contacts'] if e['kind']=='actual_touchdown'}
        lifts=[e for e in rec['contacts'] if e['kind']=='liftoff_committed'and round(500*e['time_s'])>=b]
        marks=[]
        for ix,e in enumerate(lifts):
            pair=[LEGS.index(k)for k in e['legs']]
            ids=e['target_event_ids']
            times=[]
            for leg,ident in zip(pair,ids):
                if ident in touch:
                    check(touch[ident]['legs']==[LEGS[leg]],'touchdown bound to other leg')
                    times.append(round(touch[ident]['time_s']*5000)-10*o)
            next_same=next((t for t in lifts[ix+1:]if set(e['legs']) & set(t['legs'])),None)
            stop=round(next_same['time_s']*500)*10-10*o-1 if next_same else len(raw)
            # Preserve the first-two historical definition exactly, even if alternation were to break.
            if ix<2:stop=round(lifts[ix+2]['time_s']*500)*10-10*o-1 if ix+2<len(lifts)else len(raw)
            done=None
            if len(times)==2:
                lo=max(times)
                k=confirm((raw[max(0,lo-1):stop,pair]>=.10*mass*9.81).all(1))
                if k is not None:done=(lo+k-rel*10)/5.
            if ix<2 and ix<len(rec.get('post_release_pair_events',[])):
                old=rec['post_release_pair_events'][ix]
                check(old['ids']==ids and old['confirmed_load_ms']==done,'primary drift')
            marks.append(dict(parent=i,branch=key,ordinal=ix+1,legs='+'.join(e['legs']),lift_ms=2*(round(500*e['time_s'])-b),
                touch_count=len(times),last_touch_ms=None if len(times)<2 else (max(times)-rel*10)/5.,
                confirmed_ms=done,next_same_lift=next_same is not None,
                available_after_touch_ms=None if len(times)<2 else (stop-max(times))/5.,
                ended_early=not bool(q['completed']),kind='primary'if ix<2 else 'exploratory'))
        markers.extend(marks)
        a.update(lifts=len(marks),confirmed=sum(y['confirmed_ms']is not None for y in marks),
                 fourth_lift=marks[3]['lift_ms'] if len(marks)>=4 else None,
                 fifth_lift=marks[4]['lift_ms'] if len(marks)>=5 else None,
                 first_unconfirmed=next((y['ordinal']for y in marks if y['confirmed_ms']is None),None),
                 elapsed_physics_ms=(len(raw)-10*rel)/5.,post_reference=bool(n>rel))
        if n>rel:
            a['release_z_m']=float(tr[rel,5]);a['min_post_z_m']=float(tr[rel:,5].min())
            a['end_z_m']=float(tr[-1,5]);a['end_speed_m_s']=float(np.linalg.norm(tr[-1,6:8]))
            for h in (.24,.20):
                where=np.flatnonzero(tr[rel:,5]<h);a[f'z_below_{int(h*100)}cm_ms']=None if not len(where) else int(where[0])*2
            for row in range(rel,n,5):
                series.append(dict(parent=i,branch=key,t_ms=2*(row-rel),x_m=float(tr[row,3]),y_m=float(tr[row,4]),
                                   z_m=float(tr[row,5]),speed_m_s=float(np.linalg.norm(tr[row,6:8]))))
        rows.append(a)
    return rows,markers,series
def block(out,rev,b):
    cols=[[],[],[]]
    for i in range(24*b,24*b+24):
        for v,arr in zip(cols,case(i)):v.extend(arr)
        put(out/'live.json',dict(step=len(cols[0])//4,at=now(),parent=i))
    check(len(cols[0])==96,'lost registrations')
    for name,values in zip(('branches','all_contacts','motion10ms'),cols):
        with (out/(name+'.csv')).open('w',newline='')as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for v in values for k in v)))
            writer.writeheader();writer.writerows(values)
    return dict(ok=True,planned=96,block=b,seen=sum(int(x['registered']) for x in cols[0]),
        events=len(cols[1]),events_after_two=sum(r['ordinal']>2 for r in cols[1]),
        note='Descriptive follow-up. Missing bilateral support at end of record may be censored. No pass criterion change.')
if __name__=='__main__':run('tail-'+sys.argv[1],block,int(sys.argv[1]))
