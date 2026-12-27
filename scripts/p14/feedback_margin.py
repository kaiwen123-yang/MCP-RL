"""Can the recovery risk change the decision? This audit never tunes the risk coefficient."""
from .common import BASE,POOL,read,check,sha
from .motion_export import SOURCES,write
from . import c6,c6_choice as gate,u5,j2,z5_policy as policy
import numpy as np,math,sys

TEMP=policy.CFG['temperature']
PEN=policy.CFG['feedback_penalty']


def simplex(a):
    v=np.exp(a-np.max(a))
    return v/v.sum()


def rules(x):
    f=int(x[99]);check(f in (0,1),'front foot')
    alert=any(x[offset+4+f]>15. and x[offset+39+f]>.12 for offset in (100,148))
    return np.array([(.06 if i%2==int(alert)else 0.)-.012*(i>=2)-.006*(i>=4)for i in range(6)])


def margin(scores,cost,ids,penalty=PEN):
    """All scores in return units. A learned logit must be multiplied by TEMP first."""
    check(len(ids)>0 and len(set(ids))==len(ids) and
          all(0<=i<6 for i in ids)and np.isfinite(scores).all()and np.isfinite(cost).all(),'numbers')
    f=np.array(sorted(ids),dtype=int)
    s=scores[f];r=cost[f];a=int(np.argmax(s));b=int(np.argmax(s-penalty*r))
    gap=float(np.ptp(r))
    p=simplex(s/TEMP);q=simplex((s-penalty*r)/TEMP)
    bound=float(math.tanh(penalty*gap/(4.*TEMP)))
    tv=.5*float(abs(p-q).sum())
    check(tv<=bound+2.e-12,'total variation bound')
    row=dict(n_choices=len(f),allowed=f.tolist(),values=s.tolist(),risk=r.tolist(),screen=int(f[a]),feedback=int(f[b]),changed=a!=b,
        spread=gap,max_score_shift=penalty*gap,any_score_tv_bound=bound,rule_tv=tv,
        score_margin=None,remaining_margin=None,spread_lock=False,exact_lock=False,one_choice=len(f)==1)
    if len(f)>1:
        h=np.arange(len(f))!=a
        raw=s[a]-s[h];new=raw-penalty*(r[a]-r[h])
        lock=bool(raw.min()-penalty*gap>1.e-10)
        exact=bool(new.min()>1.e-10)
        check(not lock or exact,'sufficient bound')
        check(not exact or a==b,'strict ordering')
        row.update(score_margin=float(raw.min()),remaining_margin=float(new.min()),spread_lock=lock,exact_lock=exact)
    return row


def table():
    for i in list(u5.TRAIN)[:16]:
        data=c6.signed(u5.panel(i))
        for h,g in enumerate(data['groups']):
            rows,(x,y,v,u,legal,other)=u5.block_reader(c6.UP,i,h,g)
            for j in range(3):
                check(legal[j],'predefined prefix')
                scores=rules(x[j])
                for k,tag in enumerate(gate.LEVELS):
                    z=gate.revise(v[j],k);m=margin(scores,z[:,7],gate.effective(z))
                    yield dict(parent=i,profile=rows[6*j]['profile'],pre=rows[6*j]['pre'],menu=tag,
                          passed_screen=bool(u[j,m['screen']]>0.),passed_feedback=bool(u[j,m['feedback']]>0.),
                          **m)


def actual(count):
    root=BASE/('MCP-RL-p04-'+SOURCES['c6'][:12])/'work/p04'
    for i in list(c6.NEW)[:count]:
        job=c6.job(i);k=job+'.json';note=read(root/c6.LABEL/'accepted'/k)
        check(note['source']==SOURCES['c6']and note['lease']==sha(POOL/k)
              and note['result']==sha(root/job/'result.json'),'C6 assignment')
        t=j2.signed(root,SOURCES['c6'],job)
        check(t['entered']and t['parent']==i and t['state']==sha(root/job/'integration.npz'),'unfiltered population')
        for h,g in enumerate(t['groups']):
            area=root/job/('field-'+str(h))
            check(sha(area/'trace.npz')==g['source'],'runtime data')
            with np.load(area/'trace.npz')as x:v=x['actor']
            rows={r['variant']:r for r in g['rows']}
            for kind in ['natural','traction']:
                for k,tag in enumerate(gate.LEVELS):
                    label=kind+'_'+tag
                    p=rows[label+'_screen'];q=rows[label+'_return']
                    signed=next(s for s in g['comparisons']if s['arm']==q['variant']and s['reference']==p['variant'])
                    commands=[]
                    for r in (p,q):
                        file=area/(r['saved_as']+'.npz')
                        check(sha(file)==r['trajectory_sha256'],'movement')
                        with np.load(file)as z:commands.append(z['command'])
                    check(gate.pair(q,p,commands[1],commands[0])==signed,'control comparison')
                    meta=dict(parent=i,profile=p['profile'],probe=kind,menu=tag,job=job,
                            data=note['result'],legal=signed['legal'],nominal=signed['nominal'],
                            time_ok=signed['policy_time_ok'],issued_change=signed['changed'],
                            screen_ok=p['qualified'],feedback_ok=q['qualified'],result_gain=signed['gain'],
                            result_loss=signed['damage'],first_changed_target=signed['first_action'])
                    if signed['nominal']and signed['legal']:
                        trace=v[p['actor_trace']];other=v[q['actor_trace']]
                        check(np.array_equal(trace[:199],other[:199])and
                              np.array_equal(trace[200:248],other[200:248])and
                              np.array_equal(trace[256:262],other[256:262]),'same score')
                        score=rules(trace)
                        returned=trace[200:248].reshape(6,8)
                        check(np.array_equal(score,trace[256:262])and
                              np.allclose(returned,gate.revise(trace[272:].reshape(6,8),k),atol=1.e-10,rtol=0.),'C6 parity')
                        m=margin(score,returned[:,7],gate.effective(returned))
                        check(m['screen']==p['selected']and m['feedback']==q['selected'],'actual selection')
                        check(m['changed']or not signed['changed'],'unchanged selection gave different actuations')
                        meta.update(m)
                    yield meta


def learned_margin(trace,network):
    score=trace[256:262].astype('f8')*(TEMP if network else 1.)
    values=trace[200:248].reshape(6,8)
    return margin(score,values[:,7],gate.effective(values))


def comparison(arm,ref,actors,learned,read_command):
    """Compare completed trajectories only. Preserve missed computation and unavailable evidence."""
    check(arm['feedback']==2 and ref['feedback']==1 and arm['input_sha']==ref['input_sha'],'feedback roles')
    name=arm['variant']
    rule=('rule'in name or name.startswith(('natural_','traction_')))
    issued=[read_command(t)for t in [arm,ref]]
    n=min(map(len,issued))
    dif=np.flatnonzero((issued[0][:n]!=issued[1][:n]).any(1))
    if not len(dif):check(len(issued[0])==len(issued[1]),'different lengths')
    valid=bool(arm['consumed']>=0 and ref['consumed']>=0)
    met=not any(row['probe_miss']or row['post_miss']for row in [arm,ref])
    out=dict(arm=name,reference=ref['variant'],network=not rule,legal=valid,local_deadlines=met,
             control_budgets=bool(arm['policy_time_ok'] and ref['policy_time_ok']),
             issued=bool(len(dif)),first_change=int(dif[0])if len(dif)else None,pass_arm=arm['qualified'],
             pass_reference=ref['qualified'],utility_diff=arm['utility']-ref['utility'])
    if not met or not valid:return out
    check(rule or learned,'unrecognized policy')
    a,b=[actors[r['actor_trace']]for r in [arm,ref]]
    for span in (slice(0,199),slice(200,248),slice(256,262)):
        check(np.array_equal(a[span],b[span]),'different candidates or scores')
    if rule:check(np.array_equal(rules(a),a[256:262]),'rule consistency')
    m=learned_margin(a,not rule)
    if m['screen']!=ref['selected']or m['feedback']!=arm['selected']:
        # The actor operates in native logit units. Preserve a numerical tie in the rescaled comparison.
        score=a[256:262];v=a[200:248].reshape(6,8);allowed=gate.effective(v)
        t=PEN/TEMP if not rule else PEN
        best=max(allowed,key=lambda j:score[j]-t*v[j,7])
        check(best==arm['selected'] and m['screen']==ref['selected']and not m['exact_lock']
              and abs(m['remaining_margin'])<1.e-10,'winner verification')
        out.update(numerical_tie=True)
    check((arm['selected']!=ref['selected'])or not out['issued'],'unchanged choice produced actuator difference')
    out.update(m)
    return out


def completed(lane):
    """Full implementations are intentionally read only after the entire campaign settles."""
    from .motion_export import owner
    check(lane in ('c6','u6','u5','z5','b5','h7'),'campaign')
    m,w,get=owner(lane)
    result=get(m.END)
    if lane in ('b5','c6','u6'):enabled=result['enabled']
    elif lane=='h7':enabled=result['learned']is not None
    else:enabled=result['learned']
    def units():
        if lane=='z5':
            for i in m.IDS:
                for h in range(4):
                    k=m.job(i,h);v=get(k)
                    if v['entered']:yield k,w/k,v
            return
        if lane=='u5':jobs=[m.panel(i)for i in m.TEST]
        if lane=='b5':jobs=[m.job(i)for i in m.IDS]if enabled else []
        if lane=='c6':jobs=[m.job(i)for i in [*m.NEW,*(m.EXTRA if enabled else [])]]
        if lane=='u6':jobs=[m.job(i,use)for i in m.IDS for use in ([False,True]if enabled else [False])]
        if lane=='h7':jobs=[m.job(stage,i,g)for stage in (['rule','learned']if enabled else ['rule'])for i,g in m.ids(stage)]
        for k in jobs:
            v=get(k)
            if not v['entered']:continue
            for h,g in enumerate(v['groups']):
                folder=g.get('folder','field-'+str(h))
                yield k,w/k/folder,g
    for job,d,t in units():
        check(sha(d/'trace.npz')==t['source'],'recorded actor')
        with np.load(d/'trace.npz')as f:signals=f['actor']
        rows={x['variant']:x for x in t['rows']}
        cache={}
        def command(r):
            if lane=='h7' and r['reused_motion']:
                donor=m.b5 if t['learned']else m.u6
                source=m.d.root(donor)/r['source_job']/('field-'+str(t['field']))/(r['reused_motion']+'.npz')
            else:source=d/(r['saved_as']+'.npz')
            if source not in cache:
                check(sha(source)==r['trajectory_sha256'],'signals')
                with np.load(source)as f:cache[source]=f['command']
            return cache[source]
        for name,a in rows.items():
            if not name.endswith('_return'):continue
            ref=name[:-7]+'_screen'
            if ref not in rows:continue
            p=comparison(a,rows[ref],signals,enabled,command)
            yield dict(parent=t['parent'],field=t['field'],job=job,observer=t.get('observer','default'),**p)


def full(lane):
    rows=list(completed(lane))
    if not rows:
        print(lane,'no matched comparisons')
        return
    write(lane+'/policy-margins.csv',rows)
    print(lane,'pairs',len(rows),'scored',sum('spread'in r for r in rows),'issued',sum(r['issued']for r in rows),
          'unique',sum(r.get('one_choice',False)for r in rows),'locked',sum(r.get('spread_lock',False)for r in rows))


def describe(t):
    for tag in gate.LEVELS:
        all_rows=[v for v in t if v['menu']==tag]
        z=[r for r in all_rows if 'spread'in r]
        keys=['one_choice','spread_lock','exact_lock','changed','issued_change','result_gain','result_loss']
        print(tag,len(all_rows),len(z),*[sum(v.get(key,False)for v in z)for key in keys],
              round(max(v['spread']for v in z),7),round(np.mean([v['any_score_tv_bound']for v in z]),6))


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--completed':
        full(sys.argv[2]);sys.exit(0)
    count=32 if sys.argv[1:]==['--all-rule']else 8
    check(sys.argv[1:]in ([],['--all-rule']),'panel')
    if count==8:
        train=list(table());check(len(train)==16*4*3*3,'U5 prefix')
        write('u5/early/margins.csv',train);describe(train)
    real=list(actual(count));check(len(real)==count*4*2*3,'C6 population')
    write('c6/margins-'+str(count)+'.csv',real);describe(real)
