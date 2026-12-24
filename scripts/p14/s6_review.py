"""Parent-level contrasts. Scheduling dependencies and physical input keys are separate."""
from collections import Counter,defaultdict
import numpy as np
from .common import *
from .s6_signal import extract,fit_normal,alarm

def verify_arms(d,j):
    arms=d['arms']
    check(d['positions']==j['positions'] and len(arms)==d['physical']==j['physical'],'physical accounting')
    if d['stage']!='main':
        check(len(arms)==j['positions'],'incomplete pilot')
        return
    expected=set()
    for h in (0,1):
        for a in (0,1):
            root=f'h{h}a{a}_'
            base={root+m for m in ('pre','read06','old','new')}
            check(base<=arms.keys(),'missing primary or waveform')
            expected.update(base)
            if all((arms[root+m]['choice'] or {}).get('b',0.)<0 for m in ('pre','read06')):
                expected.add(root+'zero')
    check(j['positions']==20 and set(arms)==expected,'conditional zero controls')

def record(key):
    root,j=verified_job(key)
    path=root/'control.json'
    if j['physical']==0:
        check(j['status']=='no_entry','missing trial')
        return None
    check(j['group']=='control' and j['matched'] and j['control_sha']==sha(path),'control identity')
    d=read(path)
    verify_arms(d,j)
    return d

def preference(a,b):
    # Directional win must exceed one percent of commanded route, or rescue a fall.
    unscorable={'physical_material_domain_exit','numerical_iteration_failure','reference_material_infeasible'}
    if a['stop']in unscorable or b['stop']in unscorable:return None
    if a['success']!=b['success']:return 1 if b['success'] else -1
    if not a['success']:return None
    delta=(b['progress_m']-a['progress_m'])/a['target_m']
    return int(delta>.01)-int(delta<-.01)

def screen(out,records):
    by_parent=defaultdict(set)
    table=[]; counts=Counter();levels=defaultdict(Counter)
    for k,x in records:
        if not x:continue
        parent=x['parent']; level=x['block']; a=x['arms']
        by_parent[parent].add(x['entry'])
        signs=[];physical=True
        for h in [0,1]:
            base,alt=[a[f'z{h}_'+v]for v in ('preset','minus')]
            pair=next(p for p in x['pairs'] if p['contrast']=='action' and p['left']==f'z{h}_preset')
            diff=pair['command_first'] is not None and pair['grf_first'] is not None
            physical=physical and diff
            signs.append(preference(base,alt) if diff else None)
            levels[level]['different']+=diff
            for m in (base,alt):
                levels[level][m['stop'] or ('success' if m['success'] else 'incomplete')]+=1
                levels[level]['exposed']+=int(m['actual'] is not None)
        a0,a1=a['z0_preset'],a['z1_preset']
        early=a1['cut'] is not None and a1['actual'] is not None and a1['cut']['obs']*.002>a1['actual']
        visible=bool(early and a0['cut'] is not None and a0['cut']['tick']==a1['cut']['tick'])
        flip=physical and set(signs)=={-1,1}
        gain=bool(flip and visible)
        table.append(dict(key=k,parent=parent,level=level,signs=signs,flip=flip,visible=visible,
                 both_changed=physical,usable=gain,side=x['side'],
                 control_success=a0['success'],weak_success=a1['success']))
        counts['baseline_pass']+=a0['success']
        counts['weak_pass']+=a1['success']
        counts['exposed']+=a1['actual'] is not None
    check(all(len(v)==1 for v in by_parent.values()),'reacquired prefix changed')
    for label in ('flip','usable','visible','both_changed'):
        counts[label+'_parents']=len({x['parent']for x in table if x[label]})
    ranks=[]
    for level in range(3):
        rows=[x for x in table if x['level']==level]
        ranks.append((sum(x['usable'] for x in rows),sum(x['flip']for x in rows),-level))
    chosen=-max(ranks)[2]
    go=bool(counts['flip_parents']>=4 and 2*counts['usable_parents']>=counts['flip_parents'])
    # Choose the better fixed option on the chosen development tier; ties keep nominal.
    signed=[z for c in table if c['level']==chosen for z in c['signs']if z is not None]
    preset=-.12 if sum(signed)>0 else 0.
    payload=dict(preset_b=preset,cases=table,counts=dict(counts),levels={k:dict(v)for k,v in levels.items()},selected=chosen,opportunity=go)
    return payload

def clock_rows(out,records):
    examples=[];traces={};folds={};by_source=defaultdict(Counter);replay=defaultdict(Counter)
    for k,x in records:
        if not x:continue
        parent=x['parent'];folds[parent]=(parent//2)%3
        for event in (0,1):
            for c,v in read(W/k/('replay-'+str(event)+'.json')).items():
                n=replay[c+'/'+str(event)]
                n['traces']+=1
                for method,alarm_tick in v['alarms'].items():n[method]+=int(alarm_tick is not None)
        for name,m in x['arms'].items():
            p=W/k/('run-'+name)
            pilot=read(p/'pilot.json')
            with np.load(p/'j6-clock.npz')as z:
                seq=extract(pilot,pilot['packets'],z['observation'],z['received'],x['origin'])
            traces[parent,name]=seq
            event=int(name[-1]); c=m['channel']
            for method,t in m['source_alarm'].items():
                by_source[c,method,event]['opportunities']+=1
                if t is not None:
                    by_source[c,method,event]['alarms']+=1
                    source=next(a[1]for a in pilot['packets'] if a[0]==t)
                    by_source[c,method,event]['post']+=int(m['actual'] is not None and .002*source>m['actual'])
            examples.append(dict(parent=parent,name=name,channel=c,event=event,start=m['start'],
                    actual=m['actual'],usable=m['ready'],count=len(seq)))
    standards=[(k,v)for k,v in traces.items()if k[1].endswith('_0')and v]
    models={i:fit_normal([v for k,v in standards if folds[k[0]]!=i])for i in range(3)}
    model=fit_normal([v for k,v in standards])
    false=0; timely=set();post=set(); by_profile=defaultdict(Counter)
    for x in examples:
        parent=x['parent']; seq=traces[parent,x['name']]
        fit=models[folds[parent]]
        pred=alarm(seq,fit) if '0'in fit and '1'in fit else None
        fired=pred is not None
        good=fired and x['actual'] is not None and .002*pred['source']>x['actual']
        ontime=good and .002*pred['tick']<x['start']+.046
        x.update(prediction=pred,post=good,timely=ontime)
        q=by_profile[x['channel']]
        q['arms']+=1;q['alarms']+=fired
        if not x['event']:
            false+=fired;q['false']+=fired
        if good:post.add(parent)
        if ontime:timely.add(parent);q['timely']+=1
    negatives=sum(not x['event']and x['usable']for x in examples)
    detected=bool(negatives>=44 and false<=.05*negatives and len(timely)>=6)
    return dict(same_motion={k:dict(v)for k,v in replay.items()},examples=examples,counts=dict(negatives=negatives,false=false,post_parents=len(post),
        timely_parents=len(timely)),calibration=model,signal=detected,
        by_profile={k:dict(v)for k,v in by_profile.items()},
        legacy={'/'.join(map(str,k)):dict(v)for k,v in by_source.items()})

def timing(out,records):
    from .s6_replay import timing as clock
    cases={};summary=defaultdict(Counter)
    for k,x in records:
        if not x:continue
        stages=clock(W/k)
        cases[k]=stages
        for name,slots in stages.items():
            for cut,p in slots.items():
                v=summary[str(cut)]
                v['new']+=p['new'];v['post_loss']+=p['post_loss'];v['count']+=1
                if cut<=26:v['within_26']+=int(p['new'])
    return dict(cases=cases,counts={k:dict(v)for k,v in summary.items()})

def decision(s,c,t):
    n=s['counts'];cc=c['counts']
    ready=t['counts'].get('26',{}).get('new',0)
    operational=bool(n['both_changed_parents']>=6 and cc['negatives']>=44 and ready>=120)
    select=bool(s['opportunity'] and c['signal'] and operational)
    return dict(level=s['selected'],preset_b=s.get('preset_b',0.),model=c['calibration'],
        main=select,c2=select,c3=operational,
        screening=n,clock=cc,readable_at26=ready,
        outcome='waveform_and_recovery' if select else 'feedback_only' if operational else 'review_measurements')

def comparison(out,stage,records):
    counts=Counter()
    deltas=[]
    affected=set()
    for k,x in records:
        counts['groups']+=1
        if not x:continue
        counts['physical']+=x['physical']
        for tag,v in x['arms'].items():
            counts['succeeded']+=int(v['success'])
            counts['primary']+=int(stage!='main' or tag.endswith(('_pre','_read06')))
            counts['x0']+=int(tag.endswith('_zero'))
            if v['stop']:counts[v['stop']]+=1
            if stage=='c2':counts[str(v['followup'])]+=1
            if v['choice']:counts[str(v['choice'].get('reason','alarm'))]+=1
        for p in x['pairs']:
            if p['contrast']=='hidden':continue
            a,b=[x['arms'][p[n]]for n in ('left','right')]
            change=p['command_first']is not None and p['grf_first']is not None
            counts[p['contrast']+'_pairs']+=1
            counts[p['contrast']+'_changed']+=change
            if change:affected.add(x['parent'])
            deltas.append(dict(job=k,contrast=p['contrast'],left=p['left'],right=p['right'],
                changed=change,success=int(b['success'])-int(a['success']),mm=1000*(b['progress_m']-a['progress_m']),
                slip_mm=1000*(b['slip_m']-a['slip_m']),work_J=b['work_J']-a['work_J']))
    counts['affected_parents']=len(affected)
    if stage=='main':
        controlled=set()
        different=set()
        wins=losses=0
        gains=[]
        for _,x in records:
            if not x or x['parent']>=15616:continue
            arms=x['arms']
            for a in (0,1):
                choices=[arms[f'h{h}a{a}_read06']['choice'] for h in (0,1)]
                if all(choices) and choices[0]['b']!=choices[1]['b']:different.add(x['parent'])
                for h in (0,1):
                    key=f'h{h}a{a}_'
                    p,q=arms[key+'pre'],arms[key+'read06']
                    d=preference(p,q)
                    if d:controlled.add(x['parent'])
                    wins+=int(d==1);losses+=int(d==-1)
                    gains.append(int(q['success'])-int(p['success']))
        counts.update(meaningful_weak_parents=len(controlled),split_weak_parents=len(different),wins=wins,losses=losses)
        counts['open_table']=int(len(controlled)>=12 and len(different)>0 and wins>losses and sum(gains)>=0)
    return dict(stage=stage,counts=dict(counts),contrasts=deltas)
