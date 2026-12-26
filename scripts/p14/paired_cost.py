"""Control-facing paired summaries. Keep task score, exposure and paired physical costs separate."""
from .report_round import *
import collections
def sign_flip_by_parent(pairs):
    # Integer successes per parent. No normal approximation and no IID assumption on surfaces.
    per=collections.Counter()
    for a,b in pairs:per[a['parent']]+=int(a['qualified'])-int(b['qualified'])
    deltas=[int(v)for v in per.values() if v]
    distribution=collections.Counter({0:1})
    for gap in deltas:
        new=collections.Counter()
        for total,n in distribution.items():
            new[total-gap]+=n;new[total+gap]+=n
        distribution=new
    observed=abs(sum(deltas))
    den=1<<len(deltas)
    check(sum(distribution.values())==den,'sign-flip mass')
    return dict(informative_parents=len(deltas),assignments=den,observed_net=sum(deltas),
          two_sided=sum(n for t,n in distribution.items() if abs(t)>=observed)/den,
          interpretation='Sensitivity only. Requires exchangeability within independent parent pairs under the null. No adjustment for multiple inspection.')
def arm_index(group,name,field):
    z=[a for a in group if a[field]==name]
    lut={(a['parent'],a.get('scene',a['terrain'])):a for a in z}
    check(len(lut)==len(z) and bool(z),'distinct conditions')
    return lut
def paired(group,method,base,label='variant'):
    A=arm_index(group,method,label);B=arm_index(group,base,label)
    check(A.keys()==B.keys(),'same subjects')
    pairs=[(A[k],B[k])for k in sorted(A)]
    for a,b in pairs:
        check(a['input_sha']==b['input_sha']and a['speed']==b['speed']and a['route']==b['route']
              and a['configured_n']==b['configured_n'] and a['target_m']==b['target_m'],'unmatched requests')
        for r in [a,b]:
            check(r['qualified']==bool(r['loaded_success']and r['rmse']<=r['speed']*.1),'strict definition')
    subjects=sorted({a['parent'] for a,b in pairs})
    def contrast(ps,column):
        keys=sorted({a['parent']for a,b in ps})
        if not keys:return None
        estimates=[]
        for i in keys:
            estimates.append(np.mean([float(column(a))-float(column(b))for a,b in ps if a['parent']==i]))
        rr=difference(estimates)
        return dict(mean_A=float(np.mean([column(a)for a,b in ps])),mean_B=float(np.mean([column(b)for a,b in ps])),
                    by_parent=rr)
    q=pair(group,method,base,label)
    common=[(a,b)for a,b in pairs if not a['stop']and not b['stop']and min(a['progress_m'],b['progress_m'])>.1]
    strict=[(a,b)for a,b in pairs if a['qualified']and b['qualified']]
    fields=dict(rmse=lambda r:r['rmse'],work_J=lambda r:r['work_J'],work_J_per_m=lambda r:r['work_J']/r['progress_m'],
           slip_m=lambda r:r['slip_m'],slip_per_m=lambda r:r['slip_m']/r['progress_m'],projection_Nms=lambda r:r['projection_Nms'])
    q.update(parents=len(subjects),sign_flip=sign_flip_by_parent(pairs),same_command=sum(a['ctrl_hash']==b['ctrl_hash'] for a,b in pairs),
             true_exposure=contrast(pairs,lambda r:r['patch_tick']>=0),
             exposed_and_strict=contrast(pairs,lambda r:r['qualified']and r['patch_tick']>=0),
             progress=contrast(pairs,lambda r:min(1.,max(0.,r['progress_m']/r['target_m']))),
             joint_stops=contrast(pairs,lambda r:r['stop']=='joint_range'),matched_complete=len(common),matched_strict=len(strict),
             cost_on_complete={k:contrast(common,v)for k,v in fields.items()},
             cost_on_strict={k:contrast(strict,v)for k,v in fields.items()})
    return q
def cohort(lane):
    g=read(DEST/lane/'ledger.json');rev=g['source']
    root=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04';d=[]
    for k,h,phys,_ in g['ledger']:
        if '-control-'not in k:continue
        f=root/k/'data.json';check(h==sha(f),'frozen measurements')
        d.append(read(f))
    return d
def real_rows(g):return [a for r in g for a in r.get('arms',[])]
def list_pairs(rows,ds,fn):
    return {a+'-'+b:paired(rows,a,b,fn)for a,b in ds}
def online():
    ms=[('return','M'),('return','screen'),('return','fixed'),('multi','direct'),('multi','fixed'),('fixed','M')]
    links={}
    for name in ('z','z4'):
        group=real_rows(cohort(name))
        for v in group:v['scene']=v['field']
        links[name]=list_pairs(group,ms,'name')
    before=links['z'];after=links['z4']
    target=DEST/'z4';write(target/'costs.json',links)
    for f in (before,after):
        for k,v in f.items():
            t=v['metrics']['qualified'];m=v['cost_on_complete']
            print(k,t['a'],t['b'],t['gain'],t['loss'],v['matched_complete'],[round(m[h]['by_parent']['mean'],5)for h in ('work_J_per_m','slip_per_m','rmse')])
def restricted():
    from . import v4
    groups=cohort('v4')
    fix=cohort('v5')
    replaced={(r['parent'],r['old_key']):r for g in fix for r in g['arms']}
    source=read(DEST/'v4/summary.json')
    check(len(fix)==24 and len(replaced)==source['unverified'],'all numerical failures')
    patch=[]
    for g in groups:
        for i,r in enumerate(g['arms']):
            if r['rate_error']<=1.e-5:continue
            v=replaced.pop((r['parent'],r['key']))
            check(r['trajectory_sha256']==v['old_sha'],'trajectory replacement')
            g['arms'][i]=v
            patch.append(dict(parent=r['parent'],scene=r['scene'],arm=r['variant'],original=r['qualified'],revised=v['qualified'],
                old_error=r['rate_error'],new_error=v['rate_error'],extra=v['extra_iterations'],
                first_trigger=v['first_exceedance'],first_command=v['first_command']))
    check(not replaced,'replacement scope')
    check(v4.summarize(groups)==read(DEST/'v5/summary.json')['sensitivity'],'combined aggregate')
    save_csv(DEST/'v5/changed.csv',patch)
    pairs=[('both','base'),('both','Y5'),('both','guard'),('Y5','base'),('guard','base')]
    arr=real_rows(groups)
    final={}
    for phase in ('primary','wide'):
        for mode in (0,2):
            data=[a for a in arr if a['stage']==phase and a['model']==mode]
            final[f'{phase}_{mode}']=list_pairs(data,pairs,'variant')
    write(DEST/'v5/costs.json',final)
    print('variance controls',len(patch))
def fresh():
    group=real_rows(cohort('j3'))
    results={}
    for label in ('normal','fifo','slow'):
        g=[r for r in group if r.get('stage')==label]
        if not g:continue
        ds=[('both','base')]+([('both','Y5'),('both','guard'),('Y5','base'),('guard','base')] if label!='fifo'else [])
        results[label]=list_pairs(g,ds,'variant')
    write(DEST/'j3/costs.json',results)
    print('additional',[(k,v['both-base']['pairs'])for k,v in results.items()])
if __name__=='__main__':
    for v in sys.argv[1:]:dict(online=online,restricted=restricted,fresh=fresh)[v]()
