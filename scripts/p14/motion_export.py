"""Reproducible compact exports from signed D57 runs. Original observations remain authoritative."""
from .common import *
from . import j2
import csv, importlib, numpy as np, statistics, collections
from pathlib import Path

OUT=ROOT/'results/terrain_memory/p14/motion-20261227'
SOURCES={
  "w4": "297a4f325b7ab2b5b38dd438b736785a82a916aa",
  "d4": "0533828d1572b50b91ef37caf13efe6a1c97a245",
  "e4": "55a85c2e53df78894b0a57854494df6effe8041d",
  "j4": "aafcc68ef9bc789a4ccca2ea45c4904e2ab82810",
  "b4": "b55360b9f713a709864f5e89528cd5cb495b769a",
  "d5": "71f25c95a6ade5868f9f1605cd0bd639591fdff4",
  "w5": "1410bc74e9cb0ea71931a61505d6c92ca2e94c3e",
  "z5": "6326ff202424e960179d8edb95bda00ca662a2f2",
  "e5": "1e9fd5ac2040df936174a7a8e0ac65c17ede4f80",
  "t4": "72d08fe02eb03ba0c73679a3a91dd12fd51726ed",
  "l4": "5cd9da36903dd12cc93aa49e153ce7eff018e688",
  "g4": "58d7e20902c210c8d691e81bb708c7b0c8ff0a22",
  "e6": "2bae5d446a7e4f07aa08504f9ab5d0e908c36568",
  "h4": "43a366167569b23a9d1bfe10c38b728a9fdb919c",
  "a5": "bb1e21fb426a9d630ebbd380741de961b418edff",
  "d6": "91e2f5e7ef49629d5a0f7e60cddbbe06dd6e1078",
  "u5": "e0b6623e1040e32f9893a513af50727c6b46f56b",
  "k5": "52df752c4712b07b35b0bfde0641732f25fc66de",
  "h5": "329bba749e5bf24ff253505a4a6961efecc25899",
  "c6": "fec629143a657d0044d8ad9c0e70a1f63adbbd78",
  "k6": "fb1992b5f605ff595b0f5800e66988e8336d03dc",
  "u6": "4eea607c78fd5b5a0f4605ae2a9a8ce6aad740d8",
  "k7": "60a469a1a1b68a9d266c71ddba60ea8056c9a63b",
  "b5": "2eda25b97f5724972352b50297b967ac21183e0a",
  "t5": "7edcb67b9d107c01f425df74bb045cf9956155ed",
  "h7": "34af48a5befce14add8501854e241cdce8f362e3",
  "k8": "15189a266b67ceb699fdf0e56a9aaf337c31383e"
}


def write(name,items):
    items=list(items)
    check(items,'empty export')
    f=OUT/name
    f.parent.mkdir(parents=True,exist_ok=True)
    with f.open('w',encoding='utf8') as h:
        w=csv.DictWriter(h,list(dict.fromkeys(k for a in items for k in a)),lineterminator='\n')
        w.writeheader()
        for a in items:
            w.writerow({k:json.dumps(v,separators=(',',':'),sort_keys=True,allow_nan=False) if isinstance(v,(dict,list))else v for k,v in a.items()})


def owner(lane):
    mod=importlib.import_module('p14.'+lane)
    rev=SOURCES[lane]
    w=BASE/('MCP-RL-p04-'+rev[:12])/'work/p04'
    doc=read(w/mod.LABEL/'status.json')
    check(doc['source']==rev and doc['registry']==sha(mod.REG) and set(mod.load()[0])==set(doc['tasks']),'identity')
    check(all(v['stage'] in ('done','not_selected')for v in doc['tasks'].values()),'not complete')
    def signed(k):
        p=read(w/mod.LABEL/'accepted'/(k+'.json'))
        check(p['source']==rev and p['result']==sha(w/k/'result.json') and p['lease']==sha(POOL/(k+'.json')),'receipt')
        return j2.signed(w,rev,k)
    return mod,w,signed


def diagnostic():
    d4,w,signed=owner('d4')
    rows=[]
    for g in range(len(d4.groups())):
        k=d4.job(g)
        for v in signed(k)['rows']:
            aliases=v.pop('aliases')
            for key,sha256 in aliases:
                rows.append(dict(v,diagnostic=k,original_key=key,original_sha256=sha256))
    base=signed(d4.END)
    check(len({(r['job'],r['original_key'])for r in rows})==len(rows)==base['source_failures'],'unique rows')
    check(len({(r['job'],r['key'])for r in rows})==base['replays'],'unique diagnostic sequences')
    count=collections.Counter(r['lane']+'/'+r['cause']+'/'+r['body']for r in rows)
    check(count==base['counts'],'body counts')
    groups=collections.defaultdict(list)
    for r in rows:
        groups[(r['lane'],r['study'],r['material'],r['cause'],r['body'].split('_')[-1])].append(r)
    report=[]
    for key,group in sorted(groups.items()):
        v=dict(zip(('lane','stage','material','cause','first_body_class'),key))
        v.update(positions=len(group),replays=len({(r['job'],r['key'])for r in group}),
                 parents=len({r['parent']for r in group}),pose_limit=sum(r['pose_limit']for r in group),
                 overflow=sum(r['outside_grid']>0 for r in group))
        for name in ['time','depth','z','roll','pitch']:
            v[name+'_min'],v[name+'_median'],v[name+'_max']=np.quantile([r[name]for r in group],[0,.5,1]).tolist()
        report.append(v)
    write('d4/terminal.csv',rows)
    write('d4/groups.csv',report)
    put(OUT/'d4/checks.json',base)
    print('verified terminals',len(rows),len(report),base['replays'])
