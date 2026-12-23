"""Descriptive pilot readouts. No main-outcome selection, oracle or training."""
from collections import Counter,defaultdict
from .common import W,read,check,put,sha

def record(key):
    root=W/key
    result=read(root/'result.json')
    meta=read(root/'control.json')
    check(all(result[k]==v for k,v in meta.items()),'altered pilot record')
    if not result['physical']:return result,{},[]
    f=root/'contrasts.json'
    check(sha(f)==result['contrasts'] and result['matched'],'altered pair audit')
    data=read(f)
    check(len(data['rows'])==result['positions'],'missing arm')
    return result,data['rows'],data['pairs']

def report(out,stage,deps):
    counts=Counter()
    counts['jobs']=len(deps)
    effects=[]
    groups=defaultdict(set)
    panels=defaultdict(Counter)
    for key in deps:
        r,rows,pairs=record(key)
        parent=r['parent']
        groups[parent].add(r.get('entry_sha'))
        counts['registered']+=r['positions']
        counts['physical']+=len(rows)
        counts['no_entry']+=r['positions']-len(rows)
        for name,v in rows.items():
            label=str((v['family'],v['hidden'],v['front'],v['cut'],v['mode'],v['loss'],v['delay']))
            fields=['trial', 'success' if v['success'] else 'incomplete',
                    'exposed' if v['delta'] is not None else 'unexposed',
                    'ramp' if v['start'] is not None else 'missing_ramp']
            if v['choice'] is not None:fields.append(v['choice'].get('reason','alarm'))
            else:fields.append('no_choice')
            if v.get('recovered') is not None:fields.append('recovered' if v['recovered'] else 'not_recovered')
            if v.get('complete4s'):fields.append('observed4s')
            if stage==4:fields.append('followup_'+v['followup'])
            if stage==5 and v.get('return_signal') and v['choice']:
                fields.append('timely' if v['return_signal']['available']<=v['choice']['tick'] else 'late')
            counts.update(fields)
            panels[label].update(fields)
        for pair in pairs:
            left=rows[pair['left']]
            right=rows[pair['right']]
            check(pair['equal'],'bad prefix')
            if pair['kind']=='decision':
                counts['pairs']+=1
                counts['different_port']+=int(pair['command_first'] is not None)
                counts['different_force']+=int(pair['grf_first'] is not None)
            effects.append(dict(key=key,parent=parent,**pair,
                 delta_success=int(right['success'])-int(left['success']),
                 delta_m=right['progress_m']-left['progress_m']))
    check(all(len(v)==1 for v in groups.values()),'parent replay changed across blocks')
    counts['parents']=len(groups)
    put(out/'report.json',dict(counts=counts,panels=dict(panels),pairs=effects,
        caveat='Matched pilot diagnostics only. Effects below replication noise are not evidence of utility.'))
    return dict(status='pilot_report',stage=stage,physical=0,counts=counts)

def packets(out,deps):
    """Independent, post hoc PD9 errors on REALIZED branches only. Never feeds a controller."""
    import numpy as np
    import torch
    torch.set_num_threads(1)
    check(torch.cuda.is_available(),'GPU lease')
    metrics=[]
    for k in deps:
        _,rows,_=record(k)
        for arm,v in rows.items():
            if v['start'] is None:continue
            f=W/k/('run-'+arm)/'motion.npz'
            check(sha(f)==v['motion'],'changed trajectory')
            with np.load(f,allow_pickle=False) as a:
                time=torch.as_tensor(a['ref'][:,0],device='cuda')*.002
                mask=torch.as_tensor(a['ready'],device='cuda').bool()
                y=torch.as_tensor(a['physical'][:,74:86],device='cuda').reshape(-1,4,3)[:,:,2]
                p=torch.as_tensor(a['force_estimate'],device='cuda').double()
            ok=mask & (time>=v['start']) & (time<=v['start']+v['cut']*.001)
            for h in (0,4,10,25,50):
                ix=torch.nonzero(ok & (torch.arange(len(ok),device='cuda')+h<len(ok))).flatten()
                if not ix.numel():continue
                err=torch.stack((p[ix],y[ix]))-y[ix+h]
                check(bool(err.isfinite().all()),'forecast data')
                metrics.append(dict(job=k,arm=arm,h_ms=h*2,n=len(ix),
                    rmse_N=err.square().mean((1,2)).sqrt().cpu().tolist()))
    put(out/'packets.json',dict(measures=metrics,
        channels=['held_PD9','privileged_held_ground_truth'],
        scope='Only ramp through cut. Repeated times and branches are not independent parents.'))
    return dict(status='packet_audit',physical=0,records=len(metrics),cuda=torch.cuda.get_device_name(0))
