"""Memory classes are part of the registration; individual grants are fixed at issue.
A previous successful payload may size *only* future jobs of the same class.
"""
from .common import *
from . import r
import math
from functools import lru_cache
TREV='4c7b85cd07ea8b3b58cbc015a30b7ba95142a760'
TW=BASE/('MCP-RL-p04-'+TREV[:12])/'work/p04'
# Cold start GiB, minimum after measured peaks. GPU quota is independent.
BANDS={'01':(2.25,2.),'02':(2.5,2.),'03':(2.5,2.),'04':(2.5,2.),'05':(2.5,2.),
       'forecast':(3.,2.5),'packet':(3.,2.5),'report':(.875,.625),'summary':(.75,.5),
       'gate':(.75,.5),'bridge':(.875,.625),'accounting':(.875,.625)}
RULE='peak-kib-max-pss-hwm-1.5x-plus-384mib-256mib-ceil-v1'

def kind(row):
    if row['kind']!='control':return row['kind']
    if len(row['args'])==2:return '01'
    return f"{row['args'][0]:02d}"

def peak(record):
    return max(record[k] for k in ('pss','single_hwm','child_hwm','worker_hwm'))

def amount(tag,high):
    cold,floor=BANDS[tag]
    if high is None:return cold
    return max(floor,math.ceil((high*1.5/1048576+.375)*4)/4)

@lru_cache(None)
def validate(key,digest,tag):
    base,j=verified_job(key)
    f=base/'memory.json'
    check(sha(f)==digest and j['status']!='no_entry' and j['positions']==j['physical'],'bad sizing evidence')
    v=read(f)
    check(v['job']==key and v['source']==j['source'] and v['samples']>0 and v['kind']==j['group']
          and v['args']==j['arguments'],'memory identity')
    if base.parent==TW:
        check(j['source']==TREV and key=='P04-dev-PX14T-control-size-'+tag and
              v['args'][:2]==['size',int(tag)] and v['kind']=='control','unrelated T calibration')
    else:
        check(base.parent==W and key.startswith('P04-dev-PX14U-') and j['source']==revision()
              and kind(v)==tag,'wrong memory class')
    return peak(v)

def sized(row,evidence):
    tag=kind(row)
    high=validate(*evidence,tag) if evidence else None
    cost=list(row['cost'])
    cost[1]=amount(tag,high)
    return dict(row,cost=cost,allocation=dict(class_id=tag,rule=RULE,evidence=evidence,peak_KiB=high))

def apply(rows,tasks):
    sources={}
    def consider(k,f,tag):
        if not f.is_file():return
        cert=[k,sha(f)]
        value=validate(*cert,tag)
        if tag not in sources or value>sources[tag][0]:sources[tag]=(value,cert)
    for k,t in tasks.items():
        if t['stage']=='done' and t.get('status')!='no_entry' and t.get('physical')==rows[k]['positions']:
            consider(k,W/k/'memory.json',kind(rows[k]))
    for stage in (2,3,4,5):
        tag=f'{stage:02d}'
        k='P04-dev-PX14T-control-size-'+tag
        f=TW/'P14T/accepted'/(k+'.json')
        if f.is_file() and not read(f)['blocked'] and read(TW/k/'result.json')['physical']==read(TW/k/'result.json')['positions']:
            consider(k,TW/k/'memory.json',tag)
    for k,t in tasks.items():
        if t['stage']=='new':
            tag=kind(rows[k])
            rows[k]=sized(rows[k],sources.get(tag,(0,None))[1])

def restore(rows,folder):
    for k,row in list(rows.items()):
        path=folder/'intents'/(k+'.json')
        if path.exists():
            issued=read(path)['row']
            expected=sized(row,issued['allocation']['evidence'])
            check(expected==issued,'resource-only contract mismatch '+k)
            rows[k]=expected
    return rows
