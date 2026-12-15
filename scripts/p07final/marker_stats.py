"""Aggregate the prior diagnostic rules without re-fitting, keeping early exits separate."""
from pathlib import Path
import csv,statistics as stat,math,collections,sys
P=Path(__file__).resolve().parents[2]/'results/terrain_memory/p07'
F=P/'final'

def load(file):
    with file.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def save(file,rows):
    with (F/file).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def med(g,k):
    vals=[float(r[k])for r in g if r[k]]
    return stat.median(vals) if vals else ''
def ct(g,k):return sum(int(r[k])for r in g)
def parse():
    d=load(F/'markers.csv')
    h={(r['arm'],r['seed'],r['condition']):r for r in load(P/'cause/factor/arm_summary.csv')if
       r['cohort']=='matched3'and r['panel']=='all'}
    summary=[];cross=[]
    groups=sorted(set(i['arm']for i in d))
    assert len(d)==9216 and len(groups)==8
    for seed in ('7911','7912','7913','all'):
        for arm in groups:
            g=[i for i in d if i['arm']==arm and (seed=='all' or i['seed']==seed)]
            for label,cond in [('compound','combo'),('stop','short')]:
                x=[r for r in g if r['condition']==label]
                a=h[arm,seed,cond]
                for key,col in [('joint','joint'),('fall','any_fall'),('late','late'),('pre_ok','eligible_pre'),('stop_fail','stop_fail')]:
                    assert ct(x,key)==int(a[col]),(seed,label,arm,key,col)
                if label=='stop':
                    fail=[r for r in x if r['stop_fail']=='1']
                    assert all(r['com_over']for r in fail)
                    summary.append(dict(seed=seed,arm=arm,condition=label,group='stop_fail',n=len(fail),
                            eligible=ct(x,'pre_ok'),com_over=ct(fail,'com_over'),base_only=len(fail)-ct(fail,'com_over'),
                            missed_50=len(fail)-ct(fail,'base_over50'),median_peak=med(fail,'base_peak')))
                else:
                    for kind in ['all','late','full','joint']:
                        sub=[r for r in x if kind=='all' or r[kind]=='1']
                        zz=[r for r in sub if r['arm_change_mm']]
                        summary.append(dict(seed=seed,arm=arm,condition=label,group=kind,n=len(sub),eligible=len(zz),
                                    arm20=sum(bool(r['arm20'])for r in zz),tau2=sum(bool(r['tau2'])for r in zz),
                                    both=sum(bool(r['arm20'])and bool(r['tau2'])for r in zz),
                                    median_arm_mm=med(zz,'arm_change_mm'),median_tau_Nm=med(zz,'torque_change'),
                                    median_load_pp=med(zz,'front_load_pp')))
    for seed in ('7911','7912','7913'):
        group={(r['arm'],r['panel'],r['world']):r for r in d if r['seed']==seed and r['condition']=='compound'}
        for (arm,panel,world),r in group.items():
            if arm!='coupled'or r['late']!='1':continue
            z=dict(seed=seed,panel=panel,world=world)
            for a in ('band','holdband','swapband','coupled'):
                rr=group[a,panel,world]
                for k in ('joint','full','late','arm_change_mm','torque_change','front_load_pp','arm20','tau2'):
                    z[a+'_'+k]=rr[k]
            cross.append(z)
    assert len(cross)==239
    save('marker_summary.csv',summary)
    save('late_matched.csv',cross)
    for a in ('swapband','band'):
        m=[t for t in cross if t['seed']=='7913' and t[a+'_full']=='1' and t[a+'_arm_change_mm']]
        assert len(m)==175
        for key in ['arm_change_mm','torque_change']:
            deltas=[float(t['coupled_'+key])-float(t[a+'_'+key]) for t in m]
            print('7913',a,key,len(deltas),sum(t<0 for t in deltas),stat.median(deltas))
if __name__=='__main__':parse()
