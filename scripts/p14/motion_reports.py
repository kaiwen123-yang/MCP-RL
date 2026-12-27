"""Recompute reports from immutable signed batches. Invoke with lower-case lane names."""
from .common import *
from .motion_export import OUT, owner, write, diagnostic, SOURCES
from . import motion_stats as stats
import numpy as np, csv, itertools, collections
from pathlib import Path


def paired_summary(lane,rows,blocks,report,pairs):
    out=OUT/lane
    out.mkdir(exist_ok=True,parents=True)
    for n,r in enumerate(rows):
        check(r['qualified']==(r['success'] and r['unverified_lifts']==0 and r['rmse']<=r['speed']*.1),'scoring')
    put(out/'checks.json',report)
    # Each path can be traced to a signed job and trajectory, including reused trajectories.
    write(lane+'/groups.csv',(row for keys in blocks for row in stats.grouped(rows,keys)))
    for i in range(0,len(rows),1600):
        write(lane+'/rows-%02d.csv'%(i//1600+1),rows[i:i+1600])
    if pairs:
        for i in range(0,len(pairs),4500):
            write(lane+'/contrasts-%02d.csv'%(i//4500+1),pairs[i:i+4500])
    print(lane,len(rows),'logical',sum(r.get('qualified',False)for r in rows),'strict',len(pairs),'contrasts')


def prior_rows(lane):
    m,w,get=owner(lane)
    groups=get(m.END)
    rows=[];seen=set();physical=0
    for i in m.IDS:
        if lane=='w4':jobs=[m.job(i,3)]if i in m.BLOCKS['long']else [m.job(i,g) for g in range(3)]
        elif lane in ('w5','e5'):jobs=[m.job(i)]
        elif lane in ('l4','g4'):jobs=[m.job(i,g)for g in m.parts(i)]
        elif lane in ('j4','z5'):jobs=[m.job(i,h)for h in range(4)]
        else:raise ValueError(lane)
        if lane!='w5':
            entry=get(m.entry(i))
            if not entry['entered']:continue
            check(entry['state']not in seen,'same entry');seen.add(entry['state'])
        for job in jobs:
            a=get(job);physical+=a['physical']
            for x in a['rows']:
                path=w/job
                if lane=='w5' and x['same']:
                    check(len(x['source_sha'])==64,'original identity')
                else:
                    filename=x.get('saved_as',x.get('reused')or x['key'])+'.npz'
                    check(sha(path/filename)==x['trajectory_sha256'],'trajectory '+filename)
                if lane=='g4':check(sha(path/(x['key']+'-axis.npz'))==x['projection_sha'],'geometry receipt')
                if lane=='l4':check(sha(path/(x['key']+'-pd.npz'))==x['pd_sha'],'servo receipt')
                if lane=='e5':check(sha(path/(x['saved_as']+'-estimate.npz'))==x['estimate_sha256'],'state receipt')
                check(x['parent']==i,'parent')
                q=stats.enrich(x)
                q['job']=job
                rows.append(q)
    print(lane,'actual physical paths',physical,'plus starts',len(seen))
    return m,w,groups,rows


def gait_effects(rows):
    paired=[]
    for cohort in ('grid','fast','stress','long'):
        population=[r for r in rows if r['cohort']==cohort]
        pools=[(cohort,population)] if cohort!='grid'else [('grid',population)]+[
            (f'grid_{v}',[r for r in population if r['speed']==v])for v in [.3,.5,.7,.9]]
        for stage,tp in pools:
            for clock in sorted({r['clock']for r in tp}):
                group=[r for r in tp if r['clock']==clock]
                key=['profile']
                c=stage+'/'+clock
                if clock=='clean' and cohort=='long':
                    for base in ['period','short']:
                        paired.extend(stats.paired_set(group,key,'selected',base,c))
                paired.extend(stats.paired_set(group,key,'period','short',c))
                if clock=='band_fifo' or cohort=='long':continue
                for kind,weights in [
                    ('swing_factor',dict(swing=.5,period=.5,short=-.5,overlap=-.5)),
                    ('overlap_factor',dict(overlap=.5,period=.5,short=-.5,swing=-.5)),
                    ('interaction',dict(period=1.,short=1.,overlap=-1.,swing=-1.))]:
                    paired.extend(stats.paired_set(group,key,kind,'balanced',c,weights=weights))
                paired.extend(stats.paired_set(group,key,'middle','short',c))
            if cohort!='long':
                for arm in ('short','swing','overlap','period','middle'):
                    q=[r for r in tp if r['variant']==arm]
                    paired.extend(stats.paired_set(q,['profile'],'fifo','clean',stage+'/'+arm,choice='clock'))
                    if arm in ('short','period'):
                        paired.extend(stats.paired_set(q,['profile'],'band_fifo','fifo',stage+'/'+arm,choice='clock'))
    return paired


def pairs(lane,rows):
    endpoints=stats.METRICS+['per_m','energy_per_m','along','lateral','increment_residual','rms_all']
    if lane=='w4':return gait_effects(rows)
    out=[]
    if lane=='w5':
        for r in rows:
            r['grid']='wide'
        for region in ('long','stress'):
            for kind in ['both','pliant','thin','deep']:
                t=[r for r in rows if r['cohort']==region and r['profile']==kind]
                if not t:continue
                for key in ['qualified','completed','slip_m','rmse','timing_loss']:
                    before=dict(qualified='before_qualified',completed='before_completed',slip_m='before_slip',rmse='before_rmse',timing_loss='before_utility_loss')[key]
                    delta=collections.defaultdict(list)
                    for v in t:
                        if key in ['slip_m','rmse']and not (v['before_completed'] and v['completed']):continue
                        delta[v['parent']].append(float(v[key])-float(v[before]))
                    if delta:out.append(stats.paired_values(delta,len(t),key,'wide','original',region+'/'+kind,
                        'common completion' if key in ['slip_m','rmse']else 'all assigned'))
        return out
    for stage in sorted({r.get('cohort','main') for r in rows}):
        panel=[r for r in rows if r.get('cohort','main')==stage]
        for clock in sorted({r['clock']for r in panel}):
            group=[r for r in panel if r['clock']==clock]
            for speed in [None]+sorted({r['speed']for r in group}):
                t=group if speed is None else [r for r in group if r['speed']==speed]
                desc='/'.join([stage,clock,str(speed or 'all')])
                if lane=='e5':
                    for x in ('joint','velocity','force'):
                        out+=stats.paired_set(t,['profile'],x,'shadow',desc,endpoints)
                    out+=stats.paired_set(t,['profile'],'interaction','components',desc,endpoints,
                            weights=dict(joint=1.,velocity=-1.,force=-1.,shadow=1.))
                if lane=='l4' and clock!='clean':
                    for x in sorted({r['variant']for r in t}-{'raw'}):
                        out+=stats.paired_set(t,['profile'],x,'raw',desc,endpoints)
                if lane=='g4':
                    for x in ['period_50','period_100','compact_100']:
                        if not any(v['variant']==x for v in t):continue
                        out+=stats.paired_set(t,['profile'],x,x.split('_')[0]+'_0',desc,endpoints)
                    if clock!='fifo':out+=stats.paired_set(t,['profile'],'compact_100','period_100',desc,endpoints)
    return out


def motions(lane):
    m,w,rep,rows=prior_rows(lane)
    blocks=[['cohort','clock','variant'],['cohort','speed','clock','variant'],
            ['cohort','profile','clock','variant'],['cohort','speed','clock','variant','profile']]
    if lane=='e5':
        for r in rows:r['cohort']='main'
    if lane=='w5':
        sums=collections.Counter()
        for r in rows:
            sums.update(positions=1,material_queries=r['old_domain_queries'],clamped=r['first_outside_tick']is not None,
                        changed=not r['same'],reused=bool(r['reused']))
        rep=dict(rep,geometry_counts=sums)
    paired_summary(lane,rows,blocks,rep,pairs(lane,rows))


def match_force(base,run):
    """One comparison per assignment, retaining the E5 shadow as the common reference."""
    identity=['parent','key','input_sha','clock','profile','speed','variant']
    old={r['key']:r for r in base}
    targets={k for k,r in old.items()if r['variant']in ('joint','force')}
    check(len(old)==len(base) and len(targets)==len(run) and targets=={r['key']for r in run},'E6 factorial coverage')
    for a in run:
        prior=old[a['source_arm']]
        check(all(prior[k]==a[k] for k in identity) and a['before']==prior['trajectory_sha256'],'E6 upstream condition')
        check((a['ctrl_hash']==prior['ctrl_hash'])==a['unchanged'],'command identity')
        if a['first_change']is not None:
            check(a['first_clipped']is not None and a['first_change']>=a['first_clipped']+a['hold'],'force causality')
        if a['unchanged']:
            for k in ['qualified','completed','unverified_lifts','stop','rmse','work_J','slip_m']:
                check(a.get(k)==prior.get(k),'same command, different outcome')
        yield dict(stats.enrich(a),bound='positive_only',variant=a['variant']+'_positive',
                   source_trajectory=prior['trajectory_sha256'] if a['unchanged'] else a['trajectory_sha256'])
    for a in base:
        yield dict(stats.enrich(a),bound='30N' if a['variant'] in ('force','joint') else 'unaffected',
                   source_trajectory=a['trajectory_sha256'])


def force_effects(rows):
    outcomes=[]
    for clock in [None,'clean','band_fifo']:
        for speed in [None,.5,.7,.9]:
            panel=[r for r in rows if (clock is None or r['clock']==clock)and (speed is None or r['speed']==speed)]
            desc='/'.join([clock or 'pooled',str(speed or 'all')])
            for arm,ref in [('force_positive','force'),('joint_positive','joint'),
                            ('force_positive','shadow'),('joint_positive','shadow'),('joint_positive','velocity')]:
                outcomes+=stats.paired_set(panel,['clock','profile'],arm,ref,desc,
                          stats.METRICS+['per_m','energy_per_m','position_drift','force_clip'])
            for effect,coef in [('bound_by_velocity',dict(joint_positive=1,force_positive=-1,joint=-1,force=1)),
                      ('unbounded_interaction',dict(joint_positive=1,force_positive=-1,velocity=-1,shadow=1))]:
                outcomes+=stats.paired_set(panel,['clock','profile'],effect,'components',desc,weights=coef)
    return outcomes


def e6_report():
    m,w,get=owner('e6')
    p,w0,old=owner('e5')
    rows=[];counts=collections.defaultdict(collections.Counter);missing=[];starts=set()
    for i in m.IDS:
        a=get(m.job(i));b=old(p.job(i));init=old(p.entry(i))
        check(a['parent']==b['parent']==i and a['entered']==b['entered']==init['entered'],'entry')
        if not a['entered']:
            check(not a['rows'] and not b['rows'],'unexpected comparison');missing.append(i);continue
        check(init['state']not in starts and sha(w0/p.entry(i)/'integration.npz')==init['state'],'integration')
        starts.add(init['state'])
        check(a['assignment']==b['assignment']==p.design(i)and len(a['rows'])==24 and len(b['rows'])==48,'panel')
        for r in match_force(b['rows'],a['rows']):
            revised=r['bound']=='positive_only'
            r['job']=m.job(i) if revised else p.job(i)
            if revised:
                prior=next(x for x in b['rows']if x['key']==r['key'])
                counts[prior['variant']+'_'+r['clock']].update(n=1,old=prior['qualified'],updated=r['qualified'],
                  gains=r['qualified'] and not prior['qualified'],losses=prior['qualified']and not r['qualified'],
                  same=r['unchanged'],invalid=not r['numerical_ok'],bad=r['unverified_lifts'])
                if not r['unchanged']:
                    check(sha(w/r['job']/(r['key']+'.npz'))==r['source_trajectory'],'E6 motion')
                    check(sha(w/r['job']/(r['key']+'-estimate.npz'))==r['estimate_sha256'],'E6 force')
            else:
                check(sha(w0/r['job']/(r['saved_as']+'.npz'))==r['source_trajectory'],'E5 motion')
                check(sha(w0/r['job']/(r['saved_as']+'-estimate.npz'))==r['estimate_sha256'],'E5 force')
            rows.append(r)
    report=get(m.END)
    check(report['groups']==counts and report['missing']==missing,'E6 independent aggregate')
    blocks=[['variant'],['clock','variant'],['speed','clock','variant'],['profile','clock','variant']]
    paired_summary('e6',rows,blocks,report,force_effects(rows))


def h4_report():
    m,w,get=owner('h4')
    rows=[];paired=[]
    rep=get(m.END)
    seen=set();count=collections.defaultdict(collections.Counter)
    for i in m.IDS:
        entry=m.original(m.g4.entry(i))
        if not entry['entered']:
            check(i in rep['missing'],'entry unavailable')
            continue
        check(entry['state']not in seen,'same integration state');seen.add(entry['state'])
        for g in m.parts(i):
            key=m.job(i,g);p=get(key);old=m.g4.job(i,g)
            ref=m.original(old)
            check(p['state']==entry['state']and p['mission']==ref['mission']==m.g4.design(i),'G4 reference')
            before={(r['profile'],r['clock']):r for r in ref['rows']
                    if r['variant']=='period_0' and r['clock']in m.CFG['clocks']}
            check(len(before)==6 and len(p['rows'])==30,'H4 count')
            for r in before.values():
                check(sha(m.UP/old/(r['key']+'.npz'))==r['trajectory_sha256'],'G4 path')
                rows.append(dict(stats.enrich(r),job=old,source=m.CFG['G4'],variant='reference'))
            for r in p['rows']:
                a=before[r['profile'],r['clock']]
                check(sha(w/key/(r['key']+'.npz'))==r['trajectory_sha256'] and
                      sha(w/key/(r['key']+'-estimate.npz'))==r['estimate_sha256'],'H4 trajectory')
                check(r['reference_trajectory']==a['trajectory_sha256']and r['input_sha']==a['input_sha'],'H4 pair')
                y=stats.enrich(r)
                y['within_accel_error_change']=r['base_accel_rmse']-r['endpoint_accel_rmse']
                rows.append(dict(y,job=key,source=SOURCES['h4']))
                count[r['clock']+'/'+r['variant']].update(n=1,passed=r['qualified'],complete=r['completed'],
                                            invalid=not r['numerical_ok'],bad=r['unverified_lifts'])
    check(count==rep['summary']and len(seen)+len(rep['missing'])==len(m.IDS),'H4 report')
    measures=stats.METRICS+['integral_force_rmse','interval_force_rmse','per_m','energy_per_m',
                            'base_accel_rmse','z_rmse','contact_disagree']
    for clock in m.CFG['clocks']:
        pool=[r for r in rows if r['clock']==clock]
        for speed in [None,.3,.5,.7,.9]:
            s=pool if speed is None else [r for r in pool if r['speed']==speed]
            name=clock+'/'+str(speed or 'all')
            for variant,reference in [('balance','right'),('robust','right'),('right','left'),('robust','balance'),
                ('band1k','reference'),('right','reference'),('balance','reference'),('robust','reference')]:
                paired+=stats.paired_set(s,['profile'],variant,reference,name,measures)
            for arm in ['balance','robust']:
                changes=collections.defaultdict(list)
                for r in s:
                    if r['variant']==arm:changes[r['parent']].append(r['within_accel_error_change'])
                if changes:paired.append(stats.paired_values(changes,sum(len(a)for a in changes.values()),'within_path_accel',
                                    arm,'endpoint_on_same_path',name,'observed prefix including early stops'))
    paired_summary('h4',rows,[['clock','variant'],['clock','variant','speed'],['clock','variant','profile']],rep,paired)


def a5_report():
    m,w,get=owner('a5')
    parts={}
    for ids,group in ((m.TRAIN,'train'),(m.VAL,'validation')):
        items=[];pieces=[];entries=[];missing=[]
        for i in m.blocks(ids):
            key=m.groupkey(i)
            v=get(key);d=w/key/'packets.npz'
            check(sha(d)==v['packets']and v['first']==i,'A5 packets')
            with np.load(d)as z:x=z['x']
            check(len(x)==len(v['rows']),'A5 count')
            for a,r in zip(x,v['rows']):
                raw,obs=m.extract(r['parent'],r['field'])
                check(raw==r and np.array_equal(a,obs),'A5 original reference')
            pieces.append(x);items.extend(v['rows']);entries.extend(v['entries']);missing.extend(v['missing'])
        check(len(set(entries))==len(entries) and len(entries)+len(missing)==len(ids),'A5 denominator')
        write('a5/'+group+'-inputs.csv',items)
        parts[group]=items,np.concatenate(pieces),entries
    train,x0,in0=parts['train'];outer,x,in1=parts['validation']
    check(not set(in0)&set(in1),'different starts')
    fit=get(m.FIT);file=w/m.FIT/'frozen.npz'
    check(sha(file)==fit['weights']and fit['entries']==in0,'A5 model')
    with np.load(file)as z:params={k:z[v]for k,v in fit['keys'].items()}
    check(all(np.isfinite(v).all() for v in params.values()),'finite weights')
    q,size=m.fit_models(x0,*m.matrices(train))
    check(size==fit['sizes']and set(q)==set(params)and
          all(np.allclose(v,params[k],atol=1e-7,rtol=1e-8)for k,v in q.items()),'A5 rebuild')
    report=get(m.END)
    check(sha(w/m.END/'readout.npz')==report['predictions'],'prediction file')
    pred,mean=m.readout(params,x,m.matrices(outer)[1])
    with np.load(w/m.END/'readout.npz')as f:
        check(np.allclose(f['predictions'],pred,equal_nan=True)and
             np.allclose(f['mean'],np.asarray(mean,dtype=float),equal_nan=True),'A5 outputs')
    scores,paired=m.evaluation(outer,pred,mean)
    check(json.loads(json.dumps(scores))==report['scores']and
          json.loads(json.dumps(paired))==report['contrasts'],'A5 metrics')
    rows=[]
    for i,r in enumerate(outer):
        for k,name in enumerate(m.TARGETS):
            for h,model in enumerate(m.MODELS):
                row=dict(parent=r['parent'],speed=r['speed'],field=r['field'],natural_exposure=r['natural_exposure'],
                         model=model,target=name,observed=r['labels'][k],constant=mean[k])
                for j,key in enumerate(m.RECEIVERS):
                    value=pred[i,h,j,k]
                    row[key]=float(value)if np.isfinite(value)else None
                rows.append(row)
    write('a5/endpoints.csv',rows);write('a5/validation-scores.csv',scores);write('a5/paired.csv',paired)
    put(OUT/'a5/checks.json',{k:v for k,v in report.items()if k not in ('scores','contrasts')})
    print('A5 predictions rechecked',len(outer),'natural conditions')


def d6_report():
    m,w,get=owner('d6')
    rep=get(m.END)
    parts={}
    for lane,ids in [('w',m.w2.IDS),('j',m.JB)]:
        rows=[];physical=0
        for i in ids:
            source=m.job(lane,i);v=get(source)
            physical+=v['physical']
            for a in v['rows']:
                row=dict(a,job=source)
                if lane=='j':
                    row['variant']={0:'natural',3:'normal',7:'traction'}[row['pre']]
                check(abs(a['pole_m']-a['slip_m'])<1e-7,'W2/J4 pole')
                check(a['point_m']+1e-9>=a['positive_m']>=a['over5_m']-1e-9 and
                    a['over5_m']+1e-9>=a['over15_m']>=a['over30_m']-1e-9,'contact distance')
                rows.append(row)
        check(len(rows)==rep['coverage'][lane+'_logical']and physical==rep['coverage'][lane+'_physical'],'receipt count')
        parts[lane]=rows
    walk=parts['w'];events=parts['j']
    check(len(walk)==3072 and sum(r['alias']for r in walk)==256,'assigned aliases')
    walk_summary=[];paired=[]
    measures=['pole_m','point_m','positive_m','over5_m','over15_m','over30_m','center_m']
    costs=measures+[k+'_per_m'for k in measures]+['negative_work_J','positive_work_J','cone90_fraction']
    for speed in [None,.3,.5,.7,.9]:
        t=[r for r in walk if speed is None or r['speed']==speed]
        for policy in ['both','period']:
            part=[r for r in t if r['variant']==policy]
            g=dict(speed=speed or 'all',policy=policy,n=len(part),complete=sum(a['completed']for a in part),
                   strict=sum(a['qualified']for a in part))
            g.update({k+'_strict3':sum(a[k+'_strict3']for a in part)for k in measures})
            common=[r for r in part if r['completed']]
            if common:
                for key in costs:
                    z=[a[key]for a in common if a[key]is not None]
                    if z:g[key+'_median']=float(np.median(z))
            walk_summary.append(g)
            for tag in range(1,7):
                name=f't{tag}'
                on=[r for r in part if r['profile']in (name+'w',name+'d')]
                desc=policy+'/'+str(speed or 'all')+'/'+name
                paired+=stats.paired_set(on,[],name+'w',name+'d',desc,['qualified',*costs],choice='profile')
        desc='period/'+str(speed or 'all')+'/short'
        paired+=stats.paired_set(t,['profile'],'period','both',desc,['qualified',*costs])
        for metric in measures:
            q=stats.paired(t,['profile'],{'period':1.,'both':-1.},metric+'_strict3',desc,'period','both',force_full=True)
            if q:paired.append(q)
    dy=[]
    measures2=['forward_6ms_N','normal_6ms_N','requested_6ms_N','slip_6ms_m','loaded_6ms_s','dissipation_6ms_J',
               'forward_8ms_N','normal_8ms_N','requested_8ms_N','inferred_forward_N','prior_interval_forward_N',
               'inferred_normal_N','pulse','legal','qualified','unverified_lifts']
    exposure={(r['parent'],r['profile']):r['exposed']for r in events if r['pre']==0}
    for r in events:r['natural_exposure']=exposure[r['parent'],r['profile']]
    for split in ['train','validation']:
        for where in [None,True,False]:
            sample=[r for r in events if r['split']==split and (where is None or r['natural_exposure']==where)]
            desc=split+'/'+('all'if where is None else 'exposed'if where else'outside')
            for arm,base in [('traction','normal'),('normal','natural'),('traction','natural')]:
                for key in measures2:
                    z=stats.paired(sample,['profile'],{arm:1.,base:-1.},key,desc,arm,base,force_full=True)
                    if z:
                        z['condition']='all assigned'if z['pairs']==z['assigned']else'observed event window'
                        dy.append(z)
    write('d6/w2.csv',walk);write('d6/definitions.csv',walk_summary)
    write('d6/w2-paired.csv',paired);write('d6/j4.csv',events);write('d6/j4-paired.csv',dy)
    put(OUT/'d6/checks.json',rep)
    print('D6 checked',len(walk),len(events),len(paired),len(dy))


def u5_report():
    from . import information_bounds as bound
    m,w,get=owner('u5')
    rep=get(m.END)
    allocation=get(m.PACK)
    check(rep['learned']==allocation['enabled']and sha(w/m.PACK/'policy.npz')==allocation['digest'],'U5 policy')
    expected=list(m.variants(rep['learned']))+list(m.ANCHORS)
    all_states=set()
    units=[]
    for split,ids,stage in [('train',m.TRAIN,m.GATE),('validation',m.VAL,m.OUTER),('delivery',m.TEST,None)]:
        paths=[];effects=[];panels=[];reduced=[];missing=[]
        for i in ids:
            key=m.panel(i);doc=get(key)
            if not doc['entered']:missing.append(i);continue
            check(sha(w/key/'integration.npz')==doc['state']and doc['state']not in all_states,'U5 state')
            all_states.add(doc['state'])
            check(len(doc['groups'])==4,'four worlds')
            if stage:
                def branch(i,h):return m.block_reader(w,i,h,doc['groups'][h])
                eff,pan=bound.analyze(i,branch,reduced)
                effects.extend(eff);panels.extend(pan)
                reduced[-1]['tree_sha256']=[v['digest']for v in doc['groups']]
            for h,q in enumerate(doc['groups']):
                folder=w/key/('field-'+str(h))
                if not stage:
                    check(sha(folder/'trace.npz')==q['source']and [r['variant']for r in q['rows']]==expected,'U5 actor')
                check(q['parent']==i and q['field']==h and q['assignment']==m.motion.scene(i)[0],'assignment')
                signatures=set()
                for a in q['rows']:
                    if a['saved_as']not in signatures:
                        check(sha(folder/(a['saved_as']+'.npz'))==a['trajectory_sha256'],'U5 trajectory')
                        signatures.add(a['saved_as'])
                    r=stats.enrich(a)
                    if stage:r['variant']='pre'+str(a['pre'])+'_continuation'+str(a['assigned_post'])
                    r.update(job=key,split=split,world=h)
                    check(a['peak_violation']<=1.e-7 and a['peak_wrench_change']<=1.e-7 and
                          a['probe_internal_ticks']<=3,'U5 constraints')
                    paths.append(r)
                units.append(dict(phase=split,parent=i,job=key,world=h,assigned=len(q['rows']),
                    trajectories=len(signatures),internal_test=sum(z['probe_internal_ticks']>0 for z in q['rows']),
                    active_balance=sum(z['balanced_ticks']>0 for z in q['rows'])))
        if stage:
            rec=get(stage)
            check(rec['source_commit']==SOURCES['u5']and sha(w/stage/'matrix.npz')==rec['sha256']
                  and missing==rec['missing']and m.j4.review(paths)==rec['summary'],'training plate')
            write('u5/'+split+'-opportunity.csv',effects)
            write('u5/'+split+'-value-pairs.csv',bound.estimates(effects))
            write('u5/'+split+'-signatures.csv',panels)
            with (OUT/'u5'/(split+'-minimal.jsonl')).open('w')as f:
                for item in reduced:f.write(json.dumps(item,allow_nan=False,separators=(',',':'))+'\n')
            contrasts=[]
            for p in (0,3,7):
                for k in (0,2,4):
                    contrasts+=stats.paired_set(paths,['profile'],f'pre{p}_continuation{k+1}',
                          f'pre{p}_continuation{k}',split,stats.METRICS+['loaded15_m','balanced_ticks','rho_saved_s'])
            for a,b in ((3,0),(7,0),(7,3)):
                contrasts+=stats.paired_set(paths,['profile'],f'pre{a}_continuation0',f'pre{b}_continuation0',split)
            paired_summary('u5/'+split,paths,[['variant'],['speed','variant'],['variant','profile']],rec['summary'],contrasts)
        else:
            check(rep['missing']==missing and rep['delivered']==len(paths),'U5 implementation')
            for key in expected:
                rows=[r for r in paths if r['variant']==key]
                ctl=rep['counts'][key]
                check(ctl['n']==len(rows)and ctl['qualified']==sum(t['qualified']for t in rows)and
                      ctl['balanced']==sum(t['balanced_ticks']for t in rows)and
                      ctl['pulse']==sum(t['probe_internal_ticks']for t in rows),'U5 independent counters')
            z5_report((m,w,rep,paths))
    write('u5/worlds.csv',units)
    put(OUT/'u5/deployment.json',allocation)
    if rep['learned']:
        fits=[];scores=[]
        for budget,seed in m.PAIRS:
            key=m.model(budget,seed);model=get(key)
            check(all(sha(w/key/name)==digest for name,digest in model['files'].items()),'U5 training')
            fits.append(dict(job=key,**model))
            test=m.validation(budget,seed);v=get(test)
            check(sha(w/test/'decisions.npz')==v['decisions'],'U5 held decisions')
            for name,r in v['rows'].items():scores.append(dict(job=test,budget=budget,seed=seed,variant=name,**r))
        write('u5/learning.csv',fits);write('u5/offline.csv',scores)


def k5_report(recovery=False):
    lane='k6' if recovery else 'k5'
    m,w,get=owner(lane)
    source=m.old if recovery else m
    bag=[];metrics=[];witnesses=[];cadence=[];horizons=[]
    for j in source.IDS:
        if recovery and j==m.ID:
            key=m.REPAIR;q=get(key);root=w
            write(lane+'/reasons.csv',q['reasons'])
        elif recovery:
            key=source.job(j);q=m.prior(j);root=m.UP
        else:key=source.job(j);q=get(key);root=w
        bag.append(q)
        f=root/key/'windows.npz'
        check(q['windows']==sha(f)and q['trial']==j,'K5 original')
        flags={n:q[n]for n in ('trial','role','gait','terrain','route')}
        with np.load(f)as z:
            times=sorted(source.CFG['windows_ticks'])
            for n in times:
                base=z[f'w{n}_observed']
                has={r['method']:r for r in q['metrics']if r['case']=='as_recorded'and r['phase_ns']==0 and r['ticks']==n}
                check(len(has)==20 and len(base)==has['right']['valid'],'K5 observation records')
                clips=[]
                for name,r in has.items():
                    y=z[f'w{n}_'+name]
                    if not len(base):
                        check(recovery and j==m.ID and n==1000 and r['valid']==0 and r['rmse']is None
                              and y.shape==(0,4)and base.shape==(0,5),'missing window')
                        continue
                    e=y[:,0]-base[:,1]
                    mae=np.mean(abs(e));rmse=np.mean(e**2)**.5
                    vrmse=np.mean(np.sum((y[:,1:3]-base[:,2:4])**2,axis=1))**.5
                    zr=np.mean(y[:,3]**2)**.5
                    check(np.allclose([mae,rmse,vrmse,zr],[r[k]for k in ('mae','rmse','heading_vector_rmse','vertical_rmse')],
                          rtol=1e-10,atol=1e-10),'K5 re-scoring')
                    clips.append((name,y))
                for i,t in enumerate(base):
                    info=dict(trial=j,ticks=n,start_tick=int(t[0]),marker_mps=float(t[1]),
                         forward_marker_mps=float(t[2]),lateral_marker_mps=float(t[3]),vertical_marker_mps=float(t[4]))
                    for name,y in clips:info[name]=float(y[i,0])
                    horizons.append(info)
        metrics.extend(dict(**flags,**v)for v in q['metrics'])
        witnesses.extend(dict(**flags,**v)for v in q['sensors'])
        cadence.extend(dict(**flags,**v)for v in q['timing'])
    summary=m.combine(bag)
    check(json.loads(json.dumps(summary))==get(m.END),'K5 record means')
    with (OUT/'k5/engineering.csv').open()as h:eng=list(csv.DictReader(h))
    check(len(eng)==len(bag[0]['metrics']),'L1')
    for a,r in zip(eng,bag[0]['metrics']):
        check(a['case']==r['case']and a['method']==r['method']and int(a['ticks'])==r['ticks']and
             int(a['phase_ns'])==r['phase_ns'] and abs(float(a['rmse'])-r['rmse'])<1.e-8,'L1 repeated')
    for name,data in [('trials',metrics),('observers',witnesses),('timing',cadence),('windows',horizons),
       ('averages',summary['methods']),('paired',summary['contrasts']),('drift',summary['observer'])]:
        write(lane+'/'+name+'.csv',data)
    put(OUT/lane/'checks.json',summary)
    print(lane.upper(),len(bag),'public recordings',len(metrics),'scores',len(horizons),'windows checked')


def h5_report():
    m,w,get=owner('h5')
    report=get(m.END)
    rows=[];cnt=collections.defaultdict(collections.Counter);seen=set();missing=[]
    for i in m.IDS:
        v=get(m.entry(i))
        if not v['entered']:missing.append(i);continue
        check(v['state']not in seen and sha(w/m.entry(i)/'integration.npz')==v['state'],'H5 entry')
        seen.add(v['state'])
        for g in m.parts(i):
            job=m.job(i,g);t=get(job)
            check(t['mission']==m.design(i)and len(t['rows'])==36,'H5 denominator')
            for a in t['rows']:
                prefix=w/job
                check(sha(prefix/(a['key']+'.npz'))==a['trajectory_sha256'] and
                     sha(prefix/(a['key']+'-estimate.npz'))==a['estimate_sha256'],'observer signatures')
                with np.load(prefix/(a['key']+'-estimate.npz'))as u:
                    integrated=u['integrated'].astype(float)
                    delta=.002*np.cumsum(integrated[1:]-u['endpoint'][1:],axis=0)
                    check(abs(float(np.linalg.norm(delta,axis=1).max())-a['peak_dv_direct'])<1.e-4,'increment check')
                    truth=u['true_velocity'].astype(float)
                    er=integrated[1:]-(truth[1:]-truth[:-1])/.002
                    check(abs(np.sqrt(np.mean(er**2))-a['base_accel_rmse'])<1.e-4,'velocity')
                r=stats.enrich(a);rows.append(dict(r,job=job))
                cnt[a['clock']+'/'+a['variant']].update(n=1,passed=a['qualified'],complete=a['completed'],
                    bad=a['unverified_lifts'],drift=a['above1'],invalid=not a['numerical_ok'])
    check(report['groups']==cnt and report['missing']==missing,'H5 aggregate')
    answer=[]
    endpoints=stats.METRICS+['chord_rmse','base_accel_rmse','vz_error_rms','peak_dv_direct',
             'kinematic_active','above1','energy_per_m','per_m','accel_z_bias']
    compare=[('force_only','balance'),('force_only','right'),('balance','right'),('velocity_only','right'),
       ('robust','right'),('highpass','right'),('highpass','balance')]
    for clock in sorted({r['clock']for r in rows}):
        pool=[r for r in rows if r['clock']==clock]
        for speed in [None,.5,.9]:
            t=pool if speed is None else [r for r in pool if r['speed']==speed]
            name=clock+'/'+str(speed or 'all')
            for a,b in compare:
                answer+=stats.paired_set(t,['profile'],a,b,name,endpoints)
            answer+=stats.paired_set(t,['profile'],'interaction','additive',name,endpoints,
                   weights=dict(balance=1.,right=1.,velocity_only=-1.,force_only=-1.))
    for arm in m.CFG['modes']:
        for level in ['effort_85','effort_115']:
            answer+=stats.paired_set([r for r in rows if r['variant']==arm],['profile'],level,'effort_100',
                       arm+'/scale',endpoints,choice='clock')
    paired_summary('h5',rows,[['clock','variant'],['speed','clock','variant'],['profile','clock','variant']],report,answer)


def c6_report():
    m,w,get=owner('c6')
    summary=get(m.END);choice=m.c
    check(summary['independent']==get(m.RULE) and summary['enabled']==get(m.PACK)['enabled'],'C6 stages')
    seen=set()
    for learned,ids,label in [(False,m.NEW,'rule'),(True,m.EXTRA,'learned')]:
        if learned and not summary['enabled']:continue
        ref=summary['extension'if learned else'independent']
        paired=[];records=[];timing=[];missing=[]
        for i in ids:
            job=m.job(i);panel=get(job);folder=w/job
            if not panel['entered']:missing.append(i);continue
            original=m.UP/m.u5.panel(i)if learned else folder
            check(sha(original/'integration.npz')==panel['state'] and panel['state']not in seen,'C6 parent seal')
            seen.add(panel['state'])
            for h,world in enumerate(panel['groups']):
                d=folder/('field-'+str(h))
                check(world['assignment']==choice.mission(i)[0] and world['source']==sha(d/'trace.npz'),'C6 source')
                with np.load(d/'trace.npz')as bundle:actors=bundle['actor']
                arms=choice.configs(learned)
                check(actors.shape==(len(arms),320)and [v['key']for v in world['rows']]==list(arms),'C6 actors')
                grouped={r['key']:r for r in world['rows']};commands={}
                for r,z in zip(world['rows'],actors):
                    f=d/(r['saved_as']+'.npz')
                    if f.name not in commands:
                        check(sha(f)==r['trajectory_sha256'],'C6 trace')
                        with np.load(f)as b:commands[f.name]=b['command']
                    if r['consumed']>=0:
                        verify=choice.revise(z[272:].reshape(6,8),arms[r['key']][-1])
                        check(np.allclose(verify,z[200:248].reshape(6,8),atol=1.e-10,rtol=0.),'recompute masks')
                    records.append(dict(stats.enrich(r),job=job,stage=label))
                for q,(a,b)in zip(world['comparisons'],choice.comparators(learned),strict=True):
                    r,t=grouped[a],grouped[b]
                    check(q==choice.pair(r,t,commands[r['saved_as']+'.npz'],commands[t['saved_as']+'.npz']),'timed comparison')
                    timing.append(dict(q,job=job,parent=i,field=h,surface=r['profile'],speed=r['speed']))
        check(missing==ref['missing'],'C6 missing')
        for k in choice.configs(learned):
            rows=[r for r in records if r['variant']==k];s=ref['counts'][k]
            check(len(rows)==s['n'] and sum(r['qualified']for r in rows)==s['strict'] and
                sum(r['protected_restore']for r in rows)==s['restored'],'counter parity')
        for a,b in choice.comparators(learned):
            t=[z for z in timing if z['arm']==a and z['reference']==b]
            check(len(t)==ref['contrasts'][a+'-'+b]['n'],'pair count')
            for v in (None,.5,.9):
                rows=records if not v else [r for r in records if r['speed']==v]
                paired+=stats.paired_set(rows,['profile'],a,b,str(v or 'all'),
                                     stats.METRICS+['probe_internal_ticks','balanced_ticks','loaded15_m','shear_energy_J'])
        paired_summary('c6/'+label,records,[['variant'],['variant','speed'],['variant','profile']],ref,paired)
        write('c6/'+label+'/timing.csv',timing)
    put(OUT/'c6/checks.json',summary)


def k6_report():
    return k5_report(recovery=True)


def u6_report():
    m,w,get=owner('u6')
    c=m.c
    q=get(m.END)
    check(q['independent']==get(m.RULE)and q['enabled']==get(m.PACK)['enabled'],'U6 stages')
    for flag,stage in [(False,'rule'),(True,'transfer')]:
        if flag and not q['enabled']:continue
        rows=[];timing=[];missing=[];seen=set();effects=[]
        ref=q['extension'if flag else'independent']
        for i in m.IDS:
            k=m.job(i,flag);panel=get(k)
            if not panel['entered']:missing.append(i);continue
            check(sha(w/m.job(i)/'integration.npz')==panel['state']and panel['state']not in seen,'unique entry')
            seen.add(panel['state'])
            for h,p in enumerate(panel['groups']):
                d=w/k/('field-'+str(h))
                check(p['assignment']==c.scene(i)[0]and p['source']==sha(d/'trace.npz'),'U6 trajectory')
                with np.load(d/'trace.npz')as bundle:actor,old,tau=[bundle[n]for n in ['actor','old','torque']]
                data={r['variant']:r for r in p['rows']}
                check(list(data)==list(c.configs(flag)) and actor.shape==(len(data),320)
                      and old.shape==(len(data),c.TICKS)and tau.shape==(*old.shape,12),'U6 diagnostics')
                commands={}
                for name,r in data.items():
                    j=r['actor_trace'];fname=r['saved_as']
                    f=d/(fname+'.npz')
                    if fname not in commands:
                        check(sha(f)==r['trajectory_sha256'],'raw trajectory')
                        with np.load(f)as z:commands[fname]=z['command']
                    check(r['ctrl_hash']==c.core.hash_array(commands[fname])and
                          r['trajectory_sha256']==data[fname]['trajectory_sha256'],'applied output')
                    if r['consumed']>=0:
                        a=actor[j]
                        check(np.allclose(c.c6.revise(a[272:].reshape(6,8),2),a[200:248].reshape(6,8),
                              atol=1.e-10,rtol=0.),'guard parity')
                    for val,tag in [(.05,'off_tick_05'),(.10,'off_tick'),(.20,'off_tick_20')]:
                        check(r[tag]==c.reserve_tick(old[j,:r['old_load_count']],r['event'],val,2),'load parity')
                    rows.append(dict(stats.enrich(r),job=k,stage=stage))
                for (arm,base,why),v in zip(c.contrasts(flag),p['comparisons'],strict=True):
                    a,b=data[arm],data[base]
                    check(v==c.compare(a,b,commands[a['saved_as']],commands[b['saved_as']],
                                tau[a['actor_trace']],tau[b['actor_trace']],why),'command/lift/force parity')
                    timing.append(dict(v,parent=i,field=h,surface=a['profile'],speed=a['speed'],job=k))
        check(ref['missing']==missing and ref['parents']==len(seen),'missing')
        for name in c.configs(flag):
            subset=[r for r in rows if r['variant']==name]
            v=ref['counts'][name]
            check(v['n']==len(subset) and v['strict']==sum(r['qualified']for r in subset),'results')
        metrics=['qualified','completed','utility','strict_3cm','rmse','per_m','work_J','torque_start_rmse',
                 'projection_fraction','mismatch','vxy_rmse','vz_error_rms','loaded15_m','shear_energy_J']
        for a,b,why in c.contrasts(flag):
            subset=[z for z in timing if z['arm']==a and z['reference']==b]
            expected=ref['contrasts'][a+'-'+b]
            check(sum(r['qualified_rescue']for r in subset)==expected['qual_gain'] and
                  sum(r['qualified_damage']for r in subset)==expected['qual_loss'],'timed rescue count')
            for v in (None,.5,.9):
                t=rows if not v else [r for r in rows if r['speed']==v]
                effects+=stats.paired_set(t,['profile'],a,b,why+'/'+str(v or 'all'),metrics)
        # Estimated information effects are kept apart from direct mechanical action.
        for pre in [1,2]:
            if flag:weights={'multi_p'+str(pre):1.,'masked_p'+str(pre):-1.,'multi_p0':-1.,'masked_p0':1.}
            else:weights={f'rule_{pre}_0':1.,f'rule_{pre}_1':-1.,'rule_0_0':-1.,'rule_0_1':1.}
            effects+=stats.paired_set(rows,['profile'],'p'+str(pre),'p0','visibility interaction',metrics,weights=weights)
        if flag:
            cells={f'{a}_p{p}_{k}':(1 if a=='multi'else -1)*(1 if p==2 else -1)*(1 if k=='return'else -1)
                for a in ['multi','direct']for p in [2,0]for k in ['return','screen']}
            effects+=stats.paired_set(rows,['profile'],'A*B*C','8 cells','three-way difference',metrics,weights=cells)
        paired_summary('u6/'+stage,rows,[['variant'],['variant','speed'],['variant','profile']],ref,effects)
        write('u6/'+stage+'/timing.csv',timing)
    put(OUT/'u6/checks.json',q)


def k7_report():
    m,w,get=owner('k7')
    suite=[];sensors=[];scores=[];predictions=[]
    keys=['rmse','mae','heading_vector_rmse','vertical_rmse']
    for i in m.IDS:
        a=get(m.job(i));suite.append(a)
        b=m.prior.external(i)
        labels={k:a[k]for k in ['trial','role','gait','terrain','route']}
        check(a['crc32']==b['crc32'] and b['windows']==a['base_sha'],'K7 records')
        legacy=(BASE/('MCP-RL-p04-'+SOURCES['k6'][:12])/'work/p04'/m.k6.REPAIR if i==7 else
                m.k6.UP/m.k5.job(i))/'windows.npz'
        extra=w/m.job(i)/'additional.npz'
        check(sha(legacy)==b['windows'] and sha(extra)==a['added'],'K7 window records')
        with np.load(legacy)as x,np.load(extra)as y:
            for ticks in [100,1000]:
                name='w'+str(ticks)+'_'
                truth=x[name+'observed']
                selected={q['method']:q for q in a['metrics']if q['ticks']==ticks and q['case']=='as_recorded'
                          and q['phase_ns']==0 and not q['method'].endswith('_unchanged')}
                check(len(selected)==14,'K7 main')
                frame={}
                for arm,detail in selected.items():
                    u=y[name+arm];frame[arm]=u
                    check(len(u)==len(truth)==detail['valid'],'same denominator')
                    if not len(u):
                        check(i==7 and ticks==1000 and detail['rmse']is None,'coverage')
                        continue
                    e=u[:,0]-truth[:,1]
                    mae=float(np.mean(abs(e)));mse=float(np.mean(e*e)**.5)
                    vector=float(np.mean(np.sum((u[:,1:3]-truth[:,2:4])**2,axis=1))**.5)
                    error=float(np.mean(u[:,3]**2)**.5)
                    check(np.allclose([mse,mae,vector,error],[detail[k]for k in keys],rtol=1.e-10,atol=1.e-10),
                         'K7 re-scoring')
                for j,v in enumerate(truth):
                    predictions.append(dict(trial=i,ticks=ticks,start_tick=int(v[0]),
                       **{key:float(val[j,0])for key,val in frame.items()}))
        sensors.extend(dict(**labels,**v)for v in a['sensors'])
        scores.extend(dict(**labels,**v)for v in a['metrics'])
    result=m.combine(suite)
    check(json.loads(json.dumps(result))==get(m.END),'K7 aggregation')
    check(len(scores)==738 and len(sensors)==369,'K7 profile grid')
    for name,rows in [('trials',scores),('observers',sensors),('windows',predictions),
                      ('averages',result['groups']),('paired',result['contrasts'])]:
        write('k7/'+name+'.csv',rows)
    put(OUT/'k7/checks.json',result)
    print('K7 verified',len(predictions),'windows',len(scores),'scores',len(result['contrasts']),'contrasts')


def b5_report():
    m,w,get=owner('b5')
    q=get(m.END);gate=get(m.GATE)
    check(q['gate']==gate and q['enabled']==gate['enabled'],'B5 authorization')
    output=OUT/'b5';output.mkdir(exist_ok=True,parents=True)
    put(output/'checks.json',q)
    if not q['enabled']:
        check(q['fits']==q['physical']==0,'B5 was gated')
        print('B5 opportunity threshold not reached. No learning or delivery.')
        return
    frozen=get(m.PACK);screen=m.c
    check(frozen['seeds']==m.SEEDS and frozen['digest']==sha(w/m.PACK/'joint.npz'),'B5 weights')
    models=[]
    for seed,source in zip(m.SEEDS,frozen['models'],strict=True):
        k=m.model(seed);fit=get(k)
        check(fit['learned']==source==sha(w/k/'actor.npz')and fit['budget']==2 and
              fit['training_sha256']==gate['from_sha256']and fit['training_parents']==frozen['training_parents'],
              'paired fit')
        models.append(dict(job=k,**fit))
    write('b5/models.csv',models)
    val=get(m.VAL)
    check(val['freeze']==frozen['digest']and set(val['parents']).isdisjoint(frozen['training_parents']),'validation split')
    write('b5/table.csv',val['rows']);write('b5/table-seeds.csv',val['by_seed'])
    rows=[];timing=[];seen=set();missing=[]
    for i in m.IDS:
        k=m.job(i)
        item=get(k)
        if not item['entered']:missing.append(i);continue
        check(item['state']==sha(w/k/'integration.npz')and item['state']not in seen and
              item['state']not in frozen['excluded_states'],'B5 new parent')
        seen.add(item['state'])
        for h,panel in enumerate(item['groups']):
            area=w/k/('field-'+str(h))
            check(panel['source']==sha(area/'trace.npz')and panel['assignment']==screen.scene(i)[0],'branch')
            with np.load(area/'trace.npz')as z:signal,old,torque=z['actor'],z['old'],z['torque']
            table={r['variant']:r for r in panel['rows']}
            check(list(table)==list(screen.configs())and signal.shape==(43,320),'43 programs')
            files={}
            for name,r in table.items():
                alias=r['saved_as']
                if alias not in files:
                    p=area/(alias+'.npz')
                    check(sha(p)==r['trajectory_sha256'],'motion')
                    with np.load(p)as z:files[alias]=z['command']
                check(r['trajectory_sha256']==table[alias]['trajectory_sha256']and
                      screen.run.core.hash_array(files[alias])==r['ctrl_hash'],'saved command')
                j=r['actor_trace']
                if r['consumed']>=0:
                    before=signal[j,272:].reshape(6,8);expected=screen.c6.revise(before,2)
                    check(np.allclose(signal[j,200:248].reshape(6,8),expected,atol=1.e-10,rtol=0.),'conditional scoring')
                check(r['off_tick']==screen.run.reserve_tick(old[j,:r['old_load_count']],r['event']),'support clock')
                rows.append(dict(stats.enrich(r),job=k))
            for (key,baseline,why),claim in zip(screen.contrasts(),panel['comparisons'],strict=True):
                a,b=table[key],table[baseline]
                z=screen.run.compare(a,b,files[a['saved_as']],files[b['saved_as']],
                       torque[a['actor_trace']],torque[b['actor_trace']],why)
                check(z==claim,'execution and timing')
                timing.append(dict(z,parent=i,field=h,surface=a['profile'],speed=a['speed'],job=k))
    check(missing==q['missing'] and len(rows)+len(m.IDS)==q['physical'],'assignment')
    for key,v in q['counts'].items():
        s=[r for r in rows if r['variant']==key]
        check(v['n']==len(s)and v['strict']==sum(r['qualified']for r in s),'strict check')
    pairs=[]
    metrics=['utility','qualified','completed','strict_3cm','rmse','per_m','energy_per_m','joint_margin',
             'projection_fraction','unverified_lifts','shear_energy_J','loaded15_m','max_wait_ms']
    for a,b,why in screen.contrasts():
        k=[r for r in timing if r['arm']==a and r['reference']==b]
        t=q['contrasts'][a+'-'+b]
        check(t['n']==len(k) and t['gain']==sum(r['gain']for r in k)and t['damage']==sum(r['damage']for r in k),'gain/loss')
        for v in [None,.5,.9]:
            s=rows if not v else [r for r in rows if r['speed']==v]
            pairs+=stats.paired_set(s,['profile'],a,b,why+'/'+str(v or 'all'),metrics)
    for key,weights in screen.integrals():
        pairs+=stats.paired_set(rows,['profile'],key,'contrast','interactions',metrics,weights=weights)
    paired_summary('b5',rows,[['variant'],['variant','speed'],['variant','profile']],q,pairs)
    write('b5/timing.csv',timing)


def t5_report():
    from collections import defaultdict
    import hashlib
    m,w,get=owner('t5')
    table=[];checks=[];storage=0;count=0
    for i in m.IDS:
        key=m.job(i);q=get(key)
        old=m.signed(i)
        check(q['old_data']==sha(m.UP/m.t4.job(i)/'data.json')and len(q['rows'])==32,'history source')
        checks.extend(q['checks'])
        paths=set()
        for a in q['rows']:
            if a['producer']=='T4':
                r=next(r for r in old['rows']if r['key']==a['alias'])
                check(m.prior_path(r,i)[1]==a['file_sha'] and r['ctrl_hash']==a['ctrl_hash'],'prior movement')
                e=[v for v in old['events']if v['profile']==a['profile'] and v['mode']==a['mode']]
            else:
                f=w/key/(a['alias']+'.npz')
                check(sha(f)==a['file_sha'],'motion')
                paths.add(f)
                with np.load(f)as z:check(hashlib.sha256(z['command'].tobytes()).hexdigest()
                    ==a['ctrl_hash'],'issued targets')
                src=a['key']if a['producer']=='T5'else a['key'][:-1]+'0'
                e=[v for v in q['events']if v['key']==src]
            g=m.geometry(e)
            check(len(e)==a['bookings'] and all(a[k]==v for k,v in g.items()),'recomputed visits')
            table.append(dict(stats.enrich(a),job=key))
        check(len(paths)==q['new_files'],'aliases')
        storage+=q['new_files'];count+=q['physical']
    report=get(m.END)
    check(count==report['physical_new'] and storage==report['new_files']and checks==report['checks'],'total')
    check(len(table)==report['paired_paths']==2048,'all movements')
    rows=[];per=[]
    metrics=['n_cross','disk44','disk22','overlap22','overlap11','modified','toward_rear','qualified',
             'strict_3cm','completed','slip_m','rmse','projection_fraction','energy_per_m','work_J']
    for name in m.CFG['profiles']:
        group=[r for r in table if r['profile']==name]
        terms=defaultdict(dict)
        for metric in metrics:
            full=metric not in ['slip_m','rmse','projection_fraction','energy_per_m','work_J']
            for i in m.IDS:
                subset=[a for a in group if a['parent']==i]
                check(len(subset)==16 and len({a['input_sha'] for a in subset})==1,'control and origin')
                if any(a.get(metric)is None or (not full and not a['completed'])for a in subset):continue
                v=np.array([next(r[metric]for r in subset if (r['pitch'],r['x_phase'],r['y_phase'])==s
                   and r['mode']==j)for s in m.SPECS for j in [0,1]],dtype='f8').reshape(2,4,2)
                effect=(v[:,:,0]-v[:,:,1]).mean(1)
                val=dict(persistent120=float(v[0,:,0].mean()),persistent60=float(v[1,:,0].mean()),
                    contrast60_minus120=float(v[1,:,0].mean()-v[0,:,0].mean()),
                    phase_range120=float(np.ptp(v[0,:,0])),phase_range60=float(np.ptp(v[1,:,0])),
                    retained_minus_clear120=float(effect[0]),retained_minus_clear60=float(effect[1]),
                    interaction=float(effect[1]-effect[0]))
                per.append(dict(parent=i,profile=name,metric=metric,**val))
                for label,x in val.items():terms[metric,label][i]=[x]
        for (metric,key),d in terms.items():
            rows.append(stats.paired_values(d,len(m.IDS),metric,key,'as indicated',name,
                'common completion' if metric in ['slip_m','rmse','projection_fraction','energy_per_m','work_J']else 'all starts'))
    write('t5/by-parent.csv',per);write('t5/interactions.csv',rows)
    paired_summary('t5',table,[['profile','variant'],['profile','speed','variant']],report,[])


def h7_report():
    m,w,get=owner('h7')
    d=m.d
    end=get(m.END);enabled=get(m.GATE)['enabled']
    check((end['learned']is not None)==enabled and end['stress']==get(m.STRESS)and end['rule']==get(m.RULE),
          'H7 summary')
    for stage in ['stress','rule']+(['learned']if enabled else []):
        ref=end[stage]
        rows=[];times=[];tests=[];missing=set();counts=0
        for i,g in m.ids(stage):
            key=m.job(stage,i,g)
            q=get(key);mod=d.owners[stage]
            if not q['entered']:
                missing.add(i);continue
            donor=d.signed(mod,q['source'])
            original=d.root(mod)/q['source']
            counts+=q['physical']
            check(donor['entered'],'upstream')
            if stage=='stress':
                check(q['state']==d.signed(mod,mod.entry(i))['state'],'stress start')
                groups=[(dict(folder='.',rows=q['rows']),donor,original)]
            else:
                check(q['state']==donor['state'],'queued start')
                groups=[(a,donor['groups'][a['field']],original/('field-'+str(a['field'])))for a in q['groups']]
            reference_seen=set()
            for unit,base,owner_folder in groups:
                by_name={x['key']:x for x in base['rows']};dst=w/key/unit['folder']
                programs={};commands={}
                for row in unit['rows']:
                    arm=by_name[row['original_key']];local=row['key']
                    check(arm['trajectory_sha256']==row['original_sha'],'reference')
                    origin=owner_folder/(arm.get('saved_as',arm['key'])+'.npz')
                    if row['reused_motion']:path=owner_folder/(row['reused_motion']+'.npz')
                    else:path=dst/(row.get('saved_as',local)+'.npz')
                    check(sha(path)==row['trajectory_sha256'],'actual signals')
                    check(sha(dst/row.get('correction_file',local+'-observer.npz'))==row['observer_sha256'],'correction')
                    with np.load(path)as z:a=z['command']
                    replay=dict(row)
                    d.compare(replay,a,arm,origin)
                    check(replay==row,'causal motion')
                    programs[local]=row;commands[local]=a
                    regimen='stress'if stage=='stress'else row['variant']
                    rows.append(dict(stats.enrich(row),job=key,program=regimen,observed=row['method']))
                    idx=(arm.get('field'),arm['key'])
                    if idx not in reference_seen:
                        reference_seen.add(idx)
                        method=arm['variant']if stage=='stress'else 'force_only'
                        rows.append(dict(stats.enrich(arm),job=q['source'],program=regimen,observed=method))
                if stage=='stress':continue
                check(sha(dst/'trace.npz')==unit['source'],'controller traces')
                with np.load(dst/'trace.npz')as z:torque=z['torque']
                for (a,b,why),p in zip(d.pairs(stage=='learned'),unit['comparisons'],strict=True):
                    r,v=programs[a],programs[b]
                    claim=d.c.compare(r,v,commands[a],commands[b],torque[r['actor_trace']],torque[v['actor_trace']],why)
                    check(claim==p,'servo clock')
                    times.append(dict(p,observer=unit['observer'],parent=i,field=unit['field'],profile=r['profile']))
        check(sorted(missing)==ref['missing']and counts==ref['actual'],'coverage')
        metrics=['qualified','completed','unverified_lifts','strict_3cm','above1','vxy_rmse','chord_rmse',
                 'vz_error_rms','force_rmse','rmse','per_m','energy_per_m','mismatch','projection_fraction']
        for program,clock in sorted({(r['program'],r['clock'])for r in rows}):
            cases=[r for r in rows if r['clock']==clock and r['program']==program]
            labels=[('force_pair','force_only'),('force_dwell','force_only'),('force_pair','force_dwell')]
            if stage=='stress':
                labels+=[('force_all','force_only'),('force_pair','force_all'),('right_pair','right')]
            for a,b in labels:
                tests+=stats.paired_set(cases,['profile'],a,b,program+'/'+clock,metrics,choice='observed')
        paired_summary('h7/'+stage,rows,[['program','clock','observed'],['program','clock','observed','speed']],
                       ref,tests)
        if times:write('h7/'+stage+'/timing.csv',times)
    put(OUT/'h7/checks.json',end)


def k8_report():
    m,w,get=owner('k8');v=get(m.END)
    bag=[];events=[];scores=[];series=[]
    for i in m.IDS:
        key=m.job(i);d=get(key);bag.append(d)
        prior=m.donor.external(i)
        x=m.k6.UP/m.k5.job(i)/'windows.npz';y=w/key/'switch.npz'
        check(sha(x)==prior['windows']==d['source_windows']and sha(y)==d['trace'],'window provenance')
        check(d['first']==round(m.inherited(prior)['first_abs_vz_above_1_s']/.002),'activation witness')
        check(len(d['details'])==8 and len(d['scores'])==30,'panel')
        with np.load(x)as q,np.load(y)as a:
            reference=q['w100_observed'];f=q['w100_force_only']
            for lag in m.CFG['delays']:
                start=d['first']+1+lag
                detail=[r for r in d['details']if r['wait_ticks']==lag]
                check(len(detail)==4 and len({r['prefix_sha']for r in detail})==1 and
                      all(r['first']==d['first']and r['activation']==start for r in detail),'pre-state')
                events.extend(dict(r,record=i,job=key)for r in detail)
                idx=reference[:,0]>=start;z=reference[idx];joined={}
                for name in m.CFG['modes']:
                    y0=f[idx]if name=='baseline'else a['from'+str(lag)+'_'+name]
                    check(y0.shape==(len(z),4),'suffix shape')
                    err=np.sqrt(np.sum((y0[:,1:3]-z[:,2:4])**2,axis=1)+y0[:,3]**2)
                    joined[name]=err
                    for threshold in m.LEVELS:
                        item=next(r for r in d['scores'] if (r['wait_ticks'],r['method'],r['bound'])==(lag,name,threshold))
                        new=m.score(z[:,0],err,start,threshold)
                        check(all(item[k]==val or (isinstance(val,float)and abs(item[k]-val)<1.e-10)for k,val in new.items()),
                              'independent confirmation')
                        scores.append(dict(item,record=i,activation=start))
                for j,r in enumerate(z):
                    series.append(dict(record=i,wait_ticks=lag,start=int(r[0]),end_s=.002*(r[0]+100-start),
                                  **{k:float(v[j])for k,v in joined.items()}))
    check(m.combine(bag)==v,'K8 aggregation')
    for name,records in [('groups',v['groups']),('signals',events),('criteria',scores),('windows',series)]:
        write('k8/'+name+'.csv',records)
    put(OUT/'k8/checks.json',v)
    print('K8 verified',len(events),'interventions',len(scores),'criteria',len(series),'paired valid times')


def d5_report():
    m,w,get=owner('d5')
    rows=[];groups=[]
    for i in m.PARENTS:
        for r in get(m.job(i))['rows']:
            if not r['unchanged']:check(r['trajectory_sha256']==sha(w/m.job(i)/(r['key']+'.npz')),'new path')
            rows.append(dict(r,job=m.job(i)))
    summary=get(m.END)
    for lab in m.PROFILES:
        for h in (1,2):
            a=[r for r in rows if r['profile']==lab and r['mode']==h]
            g=dict(profile=lab,mode=h,n=len(a),positions_with_changed_query=sum(r['modified_queries']>0 for r in a),
                   matched=sum(r['unchanged'] for r in a),changed_stop=sum(r['stop']!=r['prior_stop']for r in a),
                   longer=sum(r['ticks']>r['prior_ticks']for r in a),shorter=sum(r['ticks']<r['prior_ticks']for r in a),
                   median_ticks_delta=float(np.median([r['ticks']-r['prior_ticks']for r in a])),
                   stops=collections.Counter(str(r['stop'])for r in a))
            for field in ('qualified','completed'):
                dx={r['parent']:[int(r[field])-int(r['prior_'+field])]for r in a}
                g.update({field+'_'+k:v for k,v in stats.paired_values(dx,len(a),field,str(h),'original',lab).items()
                    if k in ('mean','lower','upper','positive','negative')})
            groups.append(g)
    write('d5/panel.csv',rows);write('d5/paired.csv',groups)
    put(OUT/'d5/checks.json',summary)
    print(len(rows),len(groups),summary['physical'])


def t4_report():
    m,w,get=owner('t4')
    rows=[];events=[];paired=[];groups=[]
    for i in m.IDS:
        k=m.job(i);a=get(k)
        for r in a['rows']:
            if r.get('trajectory_sha256'):check(r['trajectory_sha256']==sha(w/k/(r['key']+'.npz')),'history')
            rows.append(dict(stats.enrich(r),job=k))
        for r in a['events']:
            events.append(dict(r,parent=i,job=k))
    for material in m.CFG['profiles']:
        sample=[z for z in rows if z['profile']==material]
        for arm in m.CFG['modes'][1:]:
            paired.extend(stats.paired_set(sample,[],arm,'persistent',material))
        for speed in [None,.3,.5,.7,.9]:
            selected=[r for r in sample if r['mode']==0 and (speed is None or r['speed']==speed)]
            ids={r['parent']for r in selected}
            q=[z for z in events if z['parent']in ids and z['profile']==material and z['mode']==0]
            e=[v for v in q if v['inherited'] and v['loaded']]
            c=[v for v in e if v['cross']]
            out=dict(profile=material,speed=speed,parents=len(ids),booked=len(q),loaded=sum(v['loaded']for v in q),
                busy=sum(v['busy']for v in q),inherited=sum(v['inherited']for v in q),
                loaded_reuse=len(e),different_foot=len(c),front_to_rear=sum(v['front_to_rear']for v in c),
                multi_writer=sum(v['previous_sources']>1 for v in c),within_44=sum(v['same_disk']for v in c),
                affected_parents=len({v['parent'] for v in c}))
            if c:
                out.update({k:float(np.median([r[k]for r in c]))for k in ['time_since_prior_s','separation_at_load',
                    'estimated_separation','incoming_mm','idle_s']})
                out['median_absolute_difference_m']=float(np.median([abs(r['separation_at_load']-r['estimated_separation'])for r in c]))
            groups.append(out)
    write('t4/visits.csv',groups)
    write('t4/events.csv',events)
    paired_summary('t4',rows,[['variant'],['variant','profile'],['variant','speed']],get(m.END),paired)

def e4_report():
    m,w,get=owner('e4')
    estimates=[];models=[]
    output=OUT/'e4';output.mkdir(parents=True,exist_ok=True)
    for mode,seed in m.CASES:
        k=m.model(mode,seed);a=get(k)
        check(sha(w/k/'model.npz')==a['digest'] and a['updates']==m.CFG['updates'] and
              a['seed']==seed and a['training_parents']==list(m.w3.TRAIN),'training receipt')
        info=dict(a);series=info.pop('reports')
        check(len(series)==896,'complete transfer')
        models.append(dict(job=k,**info))
        for r in series:
            estimates.append(dict(mode=mode,seed=seed,job=k,**r))
    write('e4/models.csv',models)
    for block,name in [('diagnostic','diagnostic'),('transfer','transfer')]:
        write('e4/'+name+'.csv',(r for r in estimates if r['split']==block))
    summary=get(m.END)
    put(output/'checks.json',summary)
    metrics=['load_raw','load_pred','v_raw','v_pred','z_raw','z_pred','brier','load20_rmse','slip80_log_rmse']
    results=[];paired=[]
    for variant in ('no_veto','archive'):
        transfer=[r for r in estimates if r['split']=='transfer'and r['variant']==variant]
        for clock in ['all']+sorted({r['clock']for r in transfer}):
            t=transfer if clock=='all'else [r for r in transfer if r['clock']==clock]
            packs=collections.defaultdict(list)
            for r in t:packs[(r['parent'],r['slot'],r['mode'])].append(r)
            rows=[]
            for (i,slot,mode),series in packs.items():
                check(len(series)==len(m.CFG['seeds'])and len({v['source_sha256']for v in series})==1,'seed grouping')
                a=dict(parent=i,slot=slot,variant=mode,clock=clock)
                for key in metrics:
                    if all(r[key]is not None for r in series):
                        a[key]=float(np.mean([r[key]for r in series]))
                rows.append(a)
            for mode in m.CFG['network']:
                group=[r for r in rows if r['variant']==mode]
                item=dict(controller=variant,mode=mode,clock=clock,trajectories=len(group),
                    parents=len({v['parent']for v in group}))
                for key in metrics:
                    vals=[r[key] for r in group if key in r]
                    if vals:item[key]=float(np.mean(vals))
                for key in ('load','v','z'):
                    gaps=collections.defaultdict(list)
                    for q in group:gaps[q['parent']].append(q[key+'_pred']-q[key+'_raw'])
                    paired.append(stats.paired_values(gaps,len(group),key,mode,'mechanical',variant+'/'+clock))
                results.append(item)
            for reference in ['history','short','instant','rigid','grouped','shuffle']:
                paired.extend(stats.paired_set(rows,['slot'],'forecast',reference,variant+'/'+clock,
                     ['load_pred','v_pred','z_pred','brier','load20_rmse','slip80_log_rmse']))
    write('e4/comparison.csv',results);write('e4/paired.csv',paired)
    print(len(models),len(estimates),'model by trajectory evaluations')


def j4_report():
    from . import b4_table
    m,w,rep,rows=prior_rows('j4')
    pairs=[];exposure=[];counts=[]
    for split,group in [('train',m.TRAIN),('validation',m.VAL)]:
        t=[dict(r,variant='p'+str(r['pre'])+'_'+str(r['assigned_post'])) for r in rows if r['parent'] in group]
        ref=rep[split]
        check(ref==m.review(t),'report matches outcomes')
        known=sorted({r['parent']for r in t})
        for key in ('qualified','utility'):
            v=ref[key]
            for j in range(3):
                effects={i:[x[j]]for i,x in zip(known,v['per_parent'])}
                pairs.append(stats.paired_values(effects,len(known),key,'perfect','parent_constant',split+'/pre'+str(j)))
        for i in known:
            for h in range(4):
                r,(x,y,v,u,allowed,meta)=b4_table.read_tree(i,h)
                natural=r[0]
                for j in range(3):
                    a=r[j*6]
                    check(a['event']==natural['event'],'event clock changed before opportunity')
                    options=r[6*j:6*(j+1)]
                    counts.append(dict(split=split,parent=i,speed=a['speed'],material=a['profile'],pre_index=j,
                        available=bool(allowed[j]),all_pass=bool((u[j]>0).all()),none_pass=bool((u[j]==0).all()),
                        mixed=bool((u[j]==0).any()and (u[j]>0).any()),best=float(u[j].max()),worst=float(u[j].min()),
                        pass_choices=int((u[j]>0).sum()),unique=len({q['ctrl_hash']for q in options}),
                        screen=int((v[j,:,6]>.5).sum()),distinct_before_lift=sum(q['distinct_before_release']for q in options),
                        weighted_risk=v[j,:,7].tolist()))
                    if j==0:continue
                    row=dict(parent=i,split=split,field=h,material=a['profile'],pre=a['pre'],speed=a['speed'],
                             pulse=a.get('stimulated_ticks',0),same_entry=a['input_sha']==natural['input_sha'],
                             active_strip=a.get('contact_on_strip',False),natural_strip=natural.get('contact_on_strip',False),
                             opportunity=bool(allowed[0] and allowed[j]),
                             actual_preswitch=a['first_difference']is not None and a['first_difference']>=0,
                             motion_change_at_post0=int(a['qualified'])-int(natural['qualified']),
                             utility_change_at_post0=a['utility']-natural['utility'])
                    for metric in ('observed_force','physical_force','prior_impulse_Ns','slip_early_m'):
                        if a.get(metric)is not None and natural.get(metric)is not None:
                            row['delta_'+metric]=a[metric]-natural[metric]
                    exposure.append(row)
        for j in (3,7):
            pairs.extend(stats.paired_set(t,['profile'],'p'+str(j)+'_0','p0_0',split+'/matched_continuation'))
    write('j4/menus.csv',counts);write('j4/exposures.csv',exposure)
    for r in rows:r.update(variant=f"p{r['pre']}_{r['assigned_post']}",split='train' if r['parent']in m.TRAIN else 'validation')
    paired_summary('j4',rows,[['split','variant'],['split','speed','variant'],['split','profile','variant']],rep,pairs)


def b4_report():
    m,w,get=owner('b4')
    a=get(m.END)
    dest=OUT/'b4';dest.mkdir(exist_ok=True,parents=True)
    put(dest/'checks.json',a)
    for k,stage in [(m.GATE,'train'),(m.OUTER,'validation')]:
        q=get(k);put(dest/(stage+'.json'),q)
    if a['train']:
        fits=[];evaluations=[];rank=[];contrasts=[]
        for budget,seed in m.PAIRS:
            key=m.model(budget,seed)
            record=get(key)
            check(all(sha(w/key/p)==h for p,h in record['files'].items()),'fit artifacts')
            fits.append(dict(job=key,**record))
            test=m.evaluate(budget,seed);v=get(test)
            check(sha(w/test/'decisions.npz')==v['decisions'],'choices')
            for name,r in v['rows'].items():
                evaluations.append(dict(job=test,budget=budget,seed=seed,policy=name,**r))
            for name,r in v['metrics'].items():
                rank.append(dict(job=test,budget=budget,seed=seed,method=name,**r))
        for b in m.CFG['budgets']:
            for metric,pairs in a['budget_'+str(b)]['paired'].items():
                for name,entry in pairs.items():
                    contrasts.append(dict(name=name,metric=metric,budget=b,**entry))
        write('b4/fits.csv',fits);write('b4/evaluation.csv',evaluations);write('b4/world.csv',rank)
        write('b4/contrasts.csv',contrasts)
    print('fits',a['fits'])


def z5_report(inputs=None):
    lane='u5'if inputs is not None else 'z5'
    m,w,rep,rows=inputs if inputs is not None else prior_rows('z5')
    pairs=[];comps=[('rule_2_0','rule_0_0'),('rule_return','rule_screen'),('rule_0_0','fixed'),('grip'if lane=='z5'else'internal','origin'),('fixed','origin')]
    if lane=='u5':
        comps+=[('rule_1_return','rule_1_screen'),('rule_2_return','rule_2_screen'),('internal','fixed'),
                ('origin','natural_right'),('origin','natural_highrate')]
    if rep['learned']:
        comps.append(('multi_return','fixed'))
        comps.extend([('multi',t) for t in ['ips','direct','knn','one','constant','origin','fixed','masked']])
        comps.extend([('multi_return','multi_screen'),('multi_return','multi'),('multi_p2','multi_p0'),('multi_p1','multi_p0')])
        for kind in ('direct','multi'):
            for probe in (0,2):comps.append((kind+'_p'+str(probe)+'_return',kind+'_p'+str(probe)+'_screen'))
    for arm,ref in comps:
        for vv in [None,.5,.9]:
            t=rows if vv is None else [r for r in rows if r['speed']==vv]
            pairs+=stats.paired_set(t,['profile'],arm,ref,'all' if vv is None else str(vv),
                           stats.METRICS+['probe_internal_ticks','balanced_ticks','loaded15_m','rho_saved_s',
                                           'shear_energy_J','base_accel_rmse'])
    def interact(name,weights):
        return stats.paired_set(rows,['profile'],name,'balanced','interaction',
                ['qualified','utility','success','completed','strict_3cm','slip_m','work_J'],weights=weights)
    pairs+=interact('rule_info_traction',dict(rule_2_0=1,rule_2_1=-1,rule_0_0=-1,rule_0_1=1))
    pairs+=interact('rule_info_normal',dict(rule_1_0=1,rule_1_1=-1,rule_0_0=-1,rule_0_1=1))
    if rep['learned']:
        pairs+=interact('A_info_traction',dict(multi_p2=1,masked_p2=-1,multi_p0=-1,masked_p0=1))
        pairs+=interact('A_info_normal',dict(multi_p1=1,masked_p1=-1,multi_p0=-1,masked_p0=1))
        for labels in ('A','B','C','AB','AC','BC','ABC'):
            # Average over all factors not named in the contrast. ABC is the difference of two differences of differences.
            weights={}
            for i,j,k in itertools.product((0,1),repeat=3):
                name=('multi' if j else 'direct')+'_p'+('2'if i else'0')+('_return'if k else'_screen')
                weights[name]=float(np.prod([(2*f-1)if c in labels else .5 for c,f in zip('ABC',[i,j,k])]))
            pairs+=interact(labels,weights)
    paired_summary(lane,rows,[['variant'],['variant','speed'],['variant','profile']],rep,pairs)


if __name__=='__main__':
    methods=dict(d4=diagnostic,d5=d5_report,k8=k8_report,h7=h7_report,t5=t5_report,b5=b5_report,k7=k7_report,u6=u6_report,k6=k6_report,c6=c6_report,h5=h5_report,k5=k5_report,u5=u5_report,d6=d6_report,a5=a5_report,h4=h4_report,e6=e6_report,t4=t4_report,e4=e4_report,j4=j4_report,b4=b4_report,z5=z5_report)
    for key in sys.argv[1:]:
        if key in methods:methods[key]()
        else:motions(key)
