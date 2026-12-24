"""Same-state moving trials for capacity, observation clocks and the one waveform revision."""
from .common import *
from .s6_scene import Release,Capacity,CHANNELS,CAPS,one,acquire,np
from .s6_replay import replay
from .branches import paired

def grid(stage,parent,block):
    side=parent%2
    if stage=='s':
        for z in (0,1):
            for act in ('preset','minus'):
                key=f'z{z}_{act}'
                yield key,'clean',Release(key,side,act),Capacity(CAPS[block][z],.78 if z else 1.)
    elif stage=='c1':
        for channel in CHANNELS:
            for event in (0,1):
                key=f'{channel}_{event}'
                yield key,channel,Release(key,side,'nominal'),Capacity(10.,.52 if event else 1.,20)
    else:
        from .s6_follow import options
        yield from options(stage,parent,block)

def matches(out,items,stage,origin):
    pairs=[]
    def compare(left,right,kind,time,physical=False):
        d=paired(out/('run-'+left),out/('run-'+right),time,origin,physical_event=physical)
        pairs.append(dict(left=left,right=right,contrast=kind,from_s=time,**d))
    def event(left,right,kind):
        times=[items[key]['actual'] for key in (left,right) if items[key]['actual'] is not None]
        compare(left,right,kind,min(times)if times else None,True)
    if stage=='s':
        for z in (0,1):
            base=f'z{z}_preset'
            start=items[base]['start']
            compare(base,f'z{z}_minus','action',start+.026 if start is not None else None)
        for act in ('preset','minus'):event('z0_'+act,'z1_'+act,'hidden')
    elif stage=='c1':
        for c in CHANNELS:event(c+'_0',c+'_1','event')
    else:
        from .s6_follow import compare_options
        compare_options(stage,items,event,compare)
    return pairs

def run_group(out,row,n=None):
    stage,parent,block=row['args']
    conditions=list(grid(stage,parent,block))
    check(len(conditions)+(4 if stage=='main' else 0)==row['positions'] and len(set(i[0]for i in conditions))==len(conditions),'grid denominator')
    w,spec,stamp=acquire(out,parent,True)
    info=dict(stage=stage,parent=parent,block=block,positions=row['positions'],side=parent%2)
    if not w:
        rec=dict(**info,status='no_entry',reason=stamp['reason'],physical=0)
        put(out/'control.json',rec)
        return rec
    origin=w.ticks
    bend=1 if parent//2%2 else -1
    n=n or (2500 if stage=='c2' else 2000)
    items={}
    for name,profile,pilot,env in conditions:
        put(out/'live.json',dict(at=now(),phase=name,completed=len(items),planned=len(conditions)))
        item=one(w,spec,stamp,out,name,profile,bend,n,pilot,env)
        root=out/('run-'+name)
        decision=read(root/'pilot.json')
        item.update(start=decision['start'],choice=decision['choice'],front=decision['front'],
                    return_signal=decision['return_signal'])
        if stage=='c2':
            from .s6_follow import finalize
            finalize(stage,root,pilot,item,decision)
        items[name]=item
        if stage=='main' and name.endswith('_read06'):
            from .s6_follow import Policy
            prefix=name[:-6]
            if all((items[prefix+m]['choice']or{}).get('b',0.)<0 for m in ('pre','read06')):
                tag=prefix+'zero'
                conditions.append((tag,profile,Policy(tag,pilot.side,pilot.front,'zero',pilot.stats),env))
    contrasts=matches(out,items,stage,origin)
    if stage=='c1':
        for i in (0,1):
            doc=replay(out/('run-clean_'+str(i)),parent)
            put(out/('replay-'+str(i)+'.json'),doc)
    if stage=='table':
        for p in contrasts:
            if p['contrast']=='replica':
                a,b=items[p['left']],items[p['right']]
                check((a['trace_hash'],a['ctrl_hash'],a['stop'])==(b['trace_hash'],b['ctrl_hash'],b['stop']),'replica drift')
    check(all(v['side']==v['foot'] or not v['ready']for v in items.values()),'foot assignment')
    valid=all(m['equal']for m in contrasts)
    rec=dict(**info,status='compared',physical=len(items),steps=sum(v['steps']for v in items.values()),
             entry=sha(out/'entry-search.npz'),origin=origin,bend=bend,matched=valid,
             blocked=not valid,reason=None if valid else 'changed causal prefix')
    put(out/'control.json',dict(**rec,arms=items,pairs=contrasts))
    return dict(**rec,control_sha=sha(out/'control.json'))
