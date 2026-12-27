"""Post-hoc U5 check with a fixed rule; this is table lookup, not closed-loop deployment."""
from . import u5_early as early,c6_choice as c
from .motion_export import write
from .common import check
import numpy as np,itertools
from collections import Counter


def review(i,data,read_group):
    items=[]
    for h,group in enumerate(data['groups']):
        rows,(x,y,v,u,legal,r)=read_group(i,h,group)
        for j in range(3):
            base=rows[6*j]
            outcomes=u[j];passed=np.flatnonzero(outcomes>0.).tolist()
            allowed=[];top=[]
            for version,name in enumerate(c.LEVELS):
                adjusted=c.revise(v[j],version)
                menu=list(c.effective(adjusted))if legal[j]else[0]
                choices=early.schedule(x[j],adjusted)if legal[j]else [0,0,0]
                check(choices[1]in menu and choices[2]in menu,'masked winner')
                hold=max(float(outcomes[k])for k in menu)
                top.append(hold);allowed.append(set(menu))
                a,b,d=[rows[6*j+k]for k in choices]
                items.append(dict(parent=i,profile=base['profile'],pre=base['pre'],rule=name,legal=bool(legal[j]),
                     allowed=menu,passed=passed,direct=choices[0],screen=choices[1],feedback=choices[2],
                     direct_qualifies=a['qualified'],screen_qualifies=b['qualified'],feedback_qualifies=d['qualified'],
                     direct_utility=a['utility'],screen_utility=b['utility'],feedback_utility=d['utility'],
                     any_pass=bool(passed),excluded=bool(passed and hold==0.),
                     nominal_removed=bool(base['qualified']and 0 not in menu),best_allowed=hold,
                     ideal=float(outcomes.max()),early_wait=(base['first_unloading']-base['decision'])*2 if
                         base['decision']>=0 and base['first_unloading']>=0 else None))
            check(allowed[0]<=allowed[1]<=allowed[2]and top[0]<=top[1]<=top[2],'program nesting')
    return items


def main():
    rows=[]
    for i in early.PREFIX:
        parent=early.prior(i)
        rows.extend(review(i,parent,lambda a,h,g:c.u5.block_reader(early.ROOT5,a,h,g)))
    check(len(rows)==108,'case count')
    write('u5/early/alternative-menus.csv',rows)
    for name in c.LEVELS:
        q=[r for r in rows if r['rule']==name]
        print(name,len(q),{k:sum(r[k]for r in q)for k in ['any_pass','excluded','nominal_removed','direct_qualifies',
                     'screen_qualifies','feedback_qualifies']})
        print('feedback changes',sum(r['screen']!=r['feedback'] for r in q))
        print('feedback strict',Counter((r['screen_qualifies'],r['feedback_qualifies'])for r in q))


if __name__=='__main__':main()
