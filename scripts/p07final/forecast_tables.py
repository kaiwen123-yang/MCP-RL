"""Offline, no network. Reconcile the 11:10 P07 receipts with existing supplemental evaluations.
Run python -B scripts/p07final/forecast_tables.py from the checkout.
"""
import csv,collections,json,statistics as st,math
from forecast_readback import B,OUT,status_bytes

def read(p):return json.loads(p.read_bytes())
def key(tag):
    a,b=tag.rsplit('-',2)[-2:]
    return a,int(b)
def matches(x,y,fields):
    for k in fields:
        if k in x:
            assert k in y and math.isclose(x[k],y[k],abs_tol=1e-7), (k,x[k],y.get(k))
def select(d,fields):return {k:d[k]for k in fields.split() if k in d}
def write(name,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='')as h:
        writer=csv.DictWriter(h,fieldnames=keys,lineterminator='\n')
        writer.writeheader()
        for r in rows:
            writer.writerow({k:round(x,10)if type(x)==float else x for k,x in r.items()})
    print(name,len(rows))
def ordering(q):
    count=q['informative']
    ties=round(q['predicted_tie']*count)
    # If all predictions are tied, the observed 0 correct is not directional accuracy.
    right=round(count*q['same_order'])
    return dict(pairs=q['n'],eligible_pairs=count,correct=right,tied=ties,
        accuracy_called=right/(count-ties)if count>ties else None,
        delta_MAE_N=q['mae_delta_N'],pair_regret_N=q['mean_peak_regret_N'])
def bin_rows(pre,cal,menu=False):
    entries=cal['bins']
    weight='weight'if menu else 'n'
    total=sum(i[weight] for i in entries)
    ece=sum(i[weight]*abs(i['observed']-i['predicted'])for i in entries if i[weight])/total
    assert abs(ece-cal['ece'])<1e-6
    for x in entries:
        hist.append(dict(pre,bin=x['index'],n=x['n'],weight=x[weight],weight_total=total,
                 p_mean=x['predicted'],observed=x['observed'],ece_10=ece))
    return ece
def add_model(family,arm,seed,tag,checkpoint,entry,record):
    pre=dict(family=family,model=arm,seed=seed)
    x=entry['overall']
    matches(x,record,[k for k in cols.split() if k!='within10' or family!='J7'])
    z=entry['paired']
    if family=='J7':
        assert (x['n'],x['n_confirmed'],x['risk_known'],x['risk_positive'],z['n'],z['informative'])==(3007,2860,2864,80,120,46)
    else:
        assert (x['n'],x['n_confirmed'],x['risk_known'],x['risk_positive'],z['n'],z['informative'])==(3659,3420,3441,137,2316,78)
    if arm in ('plain','role'):assert z['predicted_tie']==1.
    pp=entry['parents']
    assert len(pp)==(15 if family=='J7'else 6)
    assert all(sum(r[k]for r in pp.values())==x[k] for k in ('n','n_confirmed','risk_known','risk_positive','risk_missed','risk_false_alarms'))
    for parent,d in pp.items():parents.append(dict(pre,parent=parent,**d))
    macro={'macro_'+k:st.mean(i[k]for i in pp.values()if i[k]is not None)for k in ('time_mae_ms','peak_mae_N','impulse_mae_Ns','risk_brier')}
    c=entry['calibration']
    row=dict(pre,**x,**macro,**ordering(z),risk_ece_10=bin_rows(pre,c),mean_predicted=c['pmean'],observed_frequency=c['frequency'],
           risk_FNR=x['risk_missed']/x['risk_positive'],risk_FPR=x['risk_false_alarms']/(x['risk_known']-x['risk_positive']),
           probability_outside_unit_interval=entry['probability_limits'][2],job='P04-dev-S7-'+tag,checkpoint=checkpoint,prediction_sha=entry['predictions.npz'])
    models.append(row)
def means(src,groups,names):
    blocks=collections.defaultdict(list)
    for t in src:blocks[tuple(t[k]for k in groups)].append(t)
    for keys,rows in blocks.items():
        z=dict(zip(groups,keys))
        assert len({t['seed']for t in rows})==len(rows)
        z.update(n_seeds=len(rows),seeds=' '.join(str(t['seed'])for t in rows))
        for k in names.split():
            y=[r[k]for r in rows if r.get(k)is not None]
            z[k]=st.mean(y)if y else None
        yield z

status=json.loads(status_bytes())
assert status['completed_audit_at']=='2026-12-15T11:10:45+08:00'
audits=[read(B/('audit-20261214-'+i+'.json'))for i in ('2136','2238')]
ext={key(t['id']):t for d in audits for t in d['external']}
raw=read(OUT/'supplement.json')
base={key(t['task']):t for t in status['predictors']}
aged={key(t['job']):t for t in status['diagnostics']}
menus={ (t['arm'],t['seed']):t for t in status['menus']}
large=status['highmem']
assert len(raw)==107 and len(base)==len(aged)==len(ext)==len(menus)==21 and len(large)==23
assert set(base)==set(aged)==set(menus)==set(ext)
assert all(any(x['name'].startswith('P04-dev-S7-'+tag+'-') and x['id'] in status['online_check']['ids'] for x in status['verified'])for tag in raw)
assert len({x['checkpoint']for x in list(base.values())+large})==44
assert len(set(i['dataset']for i in ext.values()))==1
assert len(set(i['common_row_sha']for i in audits))==1
assert len(set(i['counts']['pair_row_sha']for t,i in raw.items()if t.startswith('external-')))==1
assert status['increased']['extra']['states']=={'blocked':2,'done':2,'failed':2,'not_needed':12}
assert len(status['recovered'])==4 and len(status['incidents'])==12
assert all(t['complete']and t['optimizer_steps']==t['step']==2048 for t in list(base.values())+large)
assert all(min(t['trunk_delta'],t['decoder_delta'])>0 for t in base.values())
assert all(min(t['block_deltas'])>0 for t in large)
arms=['plain','role','action','joint','independent','tiny','full']
seeds=[7661,7662,7663]
for seed in seeds:
    assert len({base[a,seed]['schedule']for a in arms})==1
    assert len({base[a,seed]['initial']for a in arms if a!='tiny'})==1
    for family,n in [('wide',4),('rank',3)]:
        records=[i for i in large if i['seed']==seed and i['job'].startswith('P04-dev-S7-'+family+'-')]
        assert len(records)==n and len({(t['initial'],t['schedule'],t['delay_samples'])for t in records})==1
cols='n n_confirmed risk_known risk_positive time_mae_ms peak_mae_N impulse_mae_Ns risk_brier risk_missed risk_false_alarms within10'
hist=[];models=[];parents=[];stress=[];choices=[];cuts=[];lineage=[]
for a in arms:
    for s in seeds:
        rec=base[a,s]
        tag=rec['task'][11:]
        add_model('J6',a,s,tag,rec['checkpoint'],raw[tag],rec['test'])
        tag=ext[a,s]['id'][11:]
        assert raw[tag]['counts']['common_row_sha']==audits[0]['common_row_sha']
        assert raw[tag]['predictions.npz']==ext[a,s]['prediction_sha']
        add_model('J7',a,s,tag,rec['checkpoint'],raw[tag],ext[a,s])
        record=aged[a,s]
        entry=raw[record['job'][11:]]
        for view,score in record['scores'].items():
            if view=='same':
                assert score['n']==rec['test']['n'] and score['risk_missed']==rec['test']['risk_missed'] and score['risk_false_alarms']==rec['test']['risk_false_alarms']
                for k in ('time_mae_ms','peak_mae_N','risk_brier'):
                    assert math.isclose(score[k],rec['test'][k],rel_tol=3e-7), (a,s,k)
            z=entry['aged'][view]
            macro={'macro_'+k:st.mean(i[k]for i in z['by_parent'].values()if i[k] is not None) for k in ('time_mae_ms','peak_mae_N','risk_brier')}
            stress.append(dict(family='aged',model=a,seed=s,view=view,**score,**ordering(z['paired']),**macro))
        row=menus[a,s]
        assert row['weight']==rec['checkpoint']
        data=raw[f'menu-{a}-{s}']
        for view,select0 in row['summary'].items():
            x=data['menu'][view]
            all0=x['cuts']['all']
            assert all0['groups']==select0['groups'] and abs(all0['gain_N']-select0['gain_over_uniform_N'])<1e-6
            pre=dict(model=a,seed=s,view=view)
            if view.startswith('test'):
                assert (select0['groups'],select0['candidates'],all0['heterogeneous_risk'])==(332,1256,0)
            choices.append(dict(pre,**select0,ece_10=bin_rows(dict(family='menu',**pre),x['calibration'],True),
                    macro_gain_N=x['parent_equal'],same_action_peak_max_diff_N=data['zero']['peak_hat_N_same_plan']))
            for cut,z in x['cuts'].items():cuts.append(dict(pre,subset=cut,**z))
for rec in sorted(large,key=lambda t:t['job']):
    tag=rec['job'][11:]
    family='extra-ranking' if tag.startswith('extra-')else tag.split('-')[0]
    a=rec['arm'];s=rec['seed']
    add_model(family,a,s,tag,rec['checkpoint'],raw[tag],rec['test'])
    for view,score in dict(same=rec['test'],**rec['stress']).items():
        stress.append(dict(family=family,model=a,seed=s,view=view,**select(score,cols)))
for t in list(base.values())+large:
    name=(t.get('task')or t['job'])
    lineage.append(dict(job=name,parameters=t.get('trainable',t.get('params')),batch=t.get('batch',256),steps=t['optimizer_steps'],
              initial=t['initial'],schedule=t['schedule'],delay=t.get('delay_samples'),checkpoint=t['checkpoint'],receipt_sha=raw[name[11:]]['receipt']))
write('weights',lineage)
write('model_seed',models)
write('model_summary',list(means(models,['family','model'],cols+' macro_time_mae_ms macro_peak_mae_N macro_risk_brier risk_FNR risk_FPR risk_ece_10 eligible_pairs correct tied accuracy_called pair_regret_N delta_MAE_N')))
write('parents',parents)
write('pressure_seed',stress)
write('pressure_summary',list(means(stress,['family','model','view'],'time_mae_ms peak_mae_N risk_brier risk_missed risk_false_alarms')))
write('menu_seed',choices)
write('menu_subsets',cuts)
write('menu_summary',list(means(cuts,['model','view','subset'],'groups parents candidates risk_positive heterogeneous_risk predicted_span_N span_N gain_N uniform_regret_N peak_regret_N')))
write('calibration_bins',hist)
print('P07 inputs verified',len(raw),'offline forecasts',len(models),'weights',len(lineage))
