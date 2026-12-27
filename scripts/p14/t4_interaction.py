"""Secondary T4 paired contrasts and geometry. This cannot select or retune T5."""
from collections import defaultdict
import csv
import numpy as np
from .common import check
from .motion_export import OUT, write
from .motion_stats import paired_values
from .t5 import geometry
from . import t4

PROFILES=('thin_coupled','mixed_coupled')
METRICS=('qualified','strict_3cm','rmse','slip_m','per_m','work_J','projection_fraction','joint_margin')


def boolean(value):
    check(value in ('False','True'),'boolean')
    return value=='True'


def contrasts(rows):
    pairs=defaultdict(dict)
    for r in rows:
        k=int(r['parent'])
        tag=(r['profile'],r['variant'])
        check(tag not in pairs[k] and boolean(r['completed']),'duplicate or non-completer')
        pairs[k][tag]=r
    modes=t4.CFG['modes']
    check(modes[0]=='persistent' and tuple(t4.CFG['profiles'])==PROFILES,'T4 arm order')
    for h in pairs.values():
        check(set(h)=={(p,m)for p in PROFILES for m in modes},'missing profile/arm')
        for key in ('input_sha','speed','mission','layout'):
            check(len({r[key]for r in h.values()})==1 and all(r[key]for r in h.values()),'broken match '+key)
    def diff(h,p,m,v):
        f=boolean if v in ('qualified','strict_3cm')else float
        return f(h[p,m][v])-f(h[p,modes[0]][v])
    for mode in modes[1:]:
        for metric in METRICS:
            d={k:[diff(h,PROFILES[1],mode,metric)-diff(h,PROFILES[0],mode,metric)]for k,h in pairs.items()}
            check(np.isfinite(list(d.values())).all(),'nonfinite')
            a=paired_values(d,len(pairs),metric,mode,modes[0],'mixed minus thin','all completed')
            if len(pairs)>1:
                values=np.asarray(list(d.values())).ravel()
                loo=(values.sum()-values)/(len(values)-1)
                a.update(leave_one_min=float(loo.min()),leave_one_max=float(loo.max()))
            yield a


def geometry_rows(rows,events):
    g=defaultdict(list)
    for r in events:
        if r['mode']!='0':continue
        q={f:boolean(r[f])for f in ('loaded','cross','inherited','front_to_rear')}
        key=(r['profile'],int(r['parent']))
        if q['loaded']and q['inherited']:
            q.update(overlap=boolean(r['same_disk']))
        if q['loaded']and q['inherited']and q['cross']:
            q.update({f:float(r[f])for f in ('separation_at_load','approach_distance','estimated_separation')})
            q.update(previous_sources=int(r['previous_sources']),prior=int(r['last_foot']),current=int(r['foot']))
        g[key].append(q)
    for r in rows:
        if r['variant']!='persistent':continue
        k=(r['profile'],int(r['parent']))
        events=g.pop(k,[])
        check(len(events)==int(r['bookings']),'booking count')
        z=geometry(events)
        z['leg_02']=sum(u.get('prior')==0 and u.get('current')==2 for u in events)
        z['leg_13']=sum(u.get('prior')==1 and u.get('current')==3 for u in events)
        check(z['n_cross']==int(r['other_leg'])and
              z['disk44']==sum(u.get('overlap',False)and u['cross']for u in events)
              and sum(u.get('overlap',False)for u in events)==int(r['overlapping']),'geometry summary')
        yield dict(profile=k[0],parent=k[1],speed=r['speed'],**z)
    check(not g,'unexpected parent')


def main():
    def read(name):
        with (OUT/'t4'/(name+'.csv')).open()as f:
            yield from csv.DictReader(f)
    rows=list(read('rows-01'))
    check({int(r['parent'])for r in rows}==set(t4.IDS),'coverage')
    estimates=list(contrasts(rows))
    footprints=list(geometry_rows(rows,read('events')))
    write('t4/profile_interaction.csv',estimates)
    write('t4/cross_footprints.csv',footprints)
    print(len(rows),'assignments;',len(footprints),'profile-parent pairs;',len(estimates),'contrasts')


if __name__=='__main__':
    main()
