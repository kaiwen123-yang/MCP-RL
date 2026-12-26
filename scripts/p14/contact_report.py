"""Verified compact exports for the contact study. Run after p14.certify --contact."""
from .common import *
from . import j2
import numpy as np,csv,importlib
from pathlib import Path
OUT=ROOT/'results/terrain_memory/p14/contact-20261226'
def write(name,rows):
    check(len(rows)>0,'empty export')
    path=OUT/name;path.parent.mkdir(exist_ok=True,parents=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w')as f:
        w=csv.DictWriter(f,keys,lineterminator='\n');w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':'))if isinstance(v,(dict,list))else v for k,v in row.items()})
def owner(lane):
    mod=importlib.import_module('p14.'+lane)
    stamp=read(OUT/'receipts'/(lane+'.json'))
    rev=stamp['source'];w=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'
    stat=read(w/mod.LABEL/'status.json')
    check(stamp['lane']==mod.LABEL and stat['source']==rev and stat['finished']and sha(mod.REG)==stat['registry'],'identity')
    check(not stamp['technical_failure_receipts'] and not stamp['unissued']and
          stamp['signed_jobs']==len(stat['tasks']) and stamp['assets']==stamp['streams_verified'],'receipts')
    def signed(k):return j2.signed(w,rev,k)
    return mod,w,signed
def export_d2():
    m,w,f=owner('d2');a=f(m.END)
    check(len(a['scores'])==780 and len(a['source_traces'])==30,'coverage')
    put(OUT/'d2-summary.json',dict(summary=a['summary'],credit=a['credit'],traces=30,grid_solves=sum(s['evaluated']for s in a['source_traces']),extra_solves=a['extra_solve_count']))
    write('d2-traces.csv',[dict(water=r['water'],rep=r['rep'],**r['observed'])for r in a['source_traces']])
    write('d2-folds.csv',a['scores'])
    rows=[]
    for split in ('within','unseen_water'):
        for water in m.SETS:
            for mass in m.CFG['mass']:
                for form in ('','_hardening'):
                    def series(name):
                        r=[e for e in a['scores'] if e['split']==split and e['water']==water and e['mass']==mass and e['model']==name+form]
                        check(sorted(e['rep']for e in r)==list(range(10)),'folds')
                        return np.array([[e[k]for k in ('load_RMSE','withdraw_RMSE','first10_RMSE')]for e in sorted(r,key=lambda e:e['rep'])])
                    z=series('geometry');y=series('coupled')
                    for j,part in enumerate(('compression','withdrawal','first10')):
                        d=y[:,j]-z[:,j]
                        rows.append(dict(split=split,water=water,mass=mass,model='hardening'if form else 'fixed',part=part,
                          geom_N=z[:,j].mean(),coupled_N=y[:,j].mean(),coupled_sd_N=y[:,j].std(ddof=1),
                          mean_pair_N=d.mean(),min_N=d.min(),max_N=d.max(),wins=int(sum(d<0)),pairs=len(d)))
    write('d2-paired.csv',rows)

if __name__=='__main__':
    for label in sys.argv[1:]:
        check(re.fullmatch('[a-z][0-9]',label),'lane')
        globals()['export_'+label]()
