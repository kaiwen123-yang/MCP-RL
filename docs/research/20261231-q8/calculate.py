"""Reproduce Q8 same-entry comparisons using the exported rows. Python 3, NumPy, pandas."""
from pathlib import Path
import pandas as pd
import numpy as np
import json
root=Path(__file__).resolve().parent
def read(n):
    return pd.read_csv(root/(n+'.csv.gz'),low_memory=False)
a=read('cases')
assert len(a)==42176
j=pd.read_csv(root/'jobs.csv')
assert len(j)==778 and j.physical.sum()==53524
a['joint']=a.stop.eq('joint_range')
a['return_joint']=a.joint & a.ticks.between(2650,3170) & (a.mission=='turn')
a['physical_contact']=a.stop.eq('physical_fall/nonfoot')
a['bad_support']=a.unverified_lifts>0
a['zero_overrun']=a.over2ms.eq(0)&a.qualified
a['qualified_clean']=a.zero_overrun&a.all_pass
dims=['parent','cell','field']
metrics='completed qualified joint return_joint physical_contact bad_support qualified_in_time low_slip all_pass zero_overrun qualified_clean'.split()
counts=['probe_offers','gate_declines','n_active','active_no_choice','n_decisions','swing_changes','moved_feet','ramp_ticks','due_checks','ready_by_due','waiting_ticks','physical_not_ready','held_despite_load']
boot_cache={}
def interval(delta):
    delta=delta.dropna().groupby('parent').mean()
    n=len(delta)
    if n==0:return (0,None,None,None)
    if n not in boot_cache:
        boot_cache[n]=np.random.default_rng(281228).choice(n,(5000,n))
    lo,hi=np.quantile(delta.values[boot_cache[n]].mean(1),[.025,.975])
    return n,delta.mean(),lo,hi
def strings(df,name):
    df.to_csv(root/(name+'.csv'),index=False,float_format='%.8g')
scores=[]
pairs=[]
allthree=[]
def panel(tag,speed,g,mode):
    versions={k:q.set_index(dims).sort_index()for k,q in g.groupby('variant',sort=False)}
    for name,one in versions.items():
        assert one.index.is_unique
        row=dict(tag=tag,speed=speed,subset=mode,variant=name,parents=len(one.index.unique(0)),N=len(one))
        for k in metrics+counts:row[k]=int(one[k].sum())
        for k in ['vxy_rmse','load_mae','velocity_rmse','early_debt_s']:row[k]=one[k].mean()
        scores.append(row)
    if mode=='all' and tag in ('short','long','cross'):
        common=np.logical_and.reduce([versions[x].completed for x in ['P8_later','rule','Q8']])
        for name in ['P8_later','rule','Q8']:
            x=versions[name][common]
            allthree.append(dict(tag=tag,speed=speed,variant=name,parents=len(x.index.unique(0)),N=len(x),slip_cm_per_m=x.slip_per_m.mean()*100,progress_m=x.progress_m.mean(),rmse_m_s=x.rmse.mean(),load_mae=x.load_mae.mean(),vxy_rmse=x.vxy_rmse.mean(),work_J=x.work_J.mean()))
    primary={'stress':'handover','clock':'blend_force','handover':'handover','probe':'fixed_0'}.get(tag,'Q8')
    for name,y in versions.items():
        x=versions[primary]
        if name==primary:continue
        assert x.input_sha.equals(y.input_sha) and x.index.equals(y.index)
        for k in metrics+['slip_per_m','rmse','vxy_rmse','load_mae','work_J','progress_m']:
            common=x.completed&y.completed if k not in metrics else pd.Series(True,index=x.index)
            diff=(x[k].astype(float)-y[k].astype(float))[common]
            n,d,lo,hi=interval(diff)
            pairs.append(dict(tag=tag,speed=speed,subset=mode,test=primary,reference=name,metric=k,parents=n,N=len(diff),higher=(diff>0).sum(),lower=(diff<0).sum(),x=x.loc[common,k].mean(),y=y.loc[common,k].mean(),delta=d,lo95=lo,hi95=hi))
for (tag,speed),g in a.groupby(['tag','speed']):
    panel(tag,speed,g,'all')
    if tag=='long' and speed==.9:
        for m,z in g.groupby('mission'):panel(tag,speed,z,m)
    if tag=='cross':
        for cell,z in g.groupby('cell'):panel(tag,speed,z,'cell'+str(cell))
for arr,n in [(scores,'summary'),(pairs,'paired'),(allthree,'common_finish')]:strings(pd.DataFrame(arr),n)
out=[]
def contrast(tag,speed,metric,name,values):
    n,mu,lo,hi=interval(values)
    out.append(dict(tag=tag,speed=speed,term=name,metric=metric,parents=n,delta=mu,lo95=lo,hi95=hi))
for tag in ('long','short','probe'):
    for speed,g in a[a.tag.eq(tag)].groupby('speed'):
        for metric in ('qualified','qualified_in_time','all_pass','low_slip'):
            m=g.pivot(index=dims,columns='variant',values=metric).astype(float)
            if tag!='probe':
                abc=(m.Q8-m.no_handover)-(m.BN_transfer-m.BN_base)-(m.DA_transfer-m.DA_base)+(m.DN_transfer-m.DN_base)
                contrast(tag,speed,metric,'ABC',abc)
            for j in [1,2]:
                delta=m[f'packet_{j}_0']-m[f'packet_{j}_1']-m.packet_0_0+m.packet_0_1
                contrast(tag,speed,metric,'information_'+str(j),delta)
for name,g in a[a.tag.eq('cross')].groupby('variant'):
    for metric in ('joint','qualified','all_pass','waiting_ticks'):
        m=g.pivot(index=['parent','field'],columns='cell',values=metric).astype(float)
        for title,values in [('direction',(m[2]+m[3]-m[0]-m[1])/2),('phase',(m[1]+m[3]-m[0]-m[2])/2),('interaction',m[3]-m[2]-m[1]+m[0])]:
            contrast('cross',.9,metric,name+'_'+title,values)
strings(pd.DataFrame(out),'interactions')
print(len(a),len(scores),len(pairs),len(out))
