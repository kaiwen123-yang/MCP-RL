"""R9 one-shot readout for the launch handoff. Never mutates or dispatches a job."""
from .common import *
from . import r9 as p
from .r9_forecast import REV
from collections import Counter

def snapshot():
    w=p.ct.root(REV);d=w/p.LABEL
    rows,seal=p.load()
    status=read(d/'status.json');latest=read(d/'latest.json');boundary=read(d/'boundary.json')
    high=read(d/'collection.json')
    tasks=status['tasks']
    check(all(x['source']==REV for x in (status,latest,boundary,high)),'owner')
    check(seal==boundary['registry']==status['registry'] and set(rows)==set(tasks),'registry')
    check(all(x['deadline']is None and not x['wall_deadline_enabled']and not x['kill_on_conversation_end']
            for x in [status,latest,boundary]),'termination flags')
    done=Counter();running=Counter();by_stage=Counter();fields=Counter();written=[];verified=0;physics=0
    first=[];diagnoses=[];telemetry={};gate_readout=[]
    for k,t in tasks.items():
        tag=rows[k]['args'][0];stage=t['stage']
        by_stage[stage]+=1
        if stage=='done':
            done[tag]+=1
            u=p.ct.verified(REV,p.LABEL,k)
            physics+=int(t.get('physical')or 0)
            if t.get('assets'):
                a=read(PUB/'complete'/(k+'.json'))
                check(sorted(t['assets'])==sorted(z['id']for z in a['assets']),'publication')
                for asset in a['assets']:
                    check(asset['source']==REV and asset['state']=='uploaded','foreign asset')
                    written.append({name:asset[name]for name in ('id','name','size','sha256','at')})
        if stage in ('running','submitted','waiting')and (POOL/(k+'.json')).exists():
            job=read(POOL/(k+'.json'))
            if job['state']=='running':running[tag]+=1
        if tag not in p.sim.BLOCKS or stage=='new':continue
        # Only atomically sealed groups. These can already be in accepted totals.
        for f in sorted((w/k).glob('field-*/sealed-field.json')):
            g=read(f);root=f.parent
            check(sha(root/'trace.npz')==g['digest'],'field record')
            fields[tag]+=len(g['rows'])
            if tag=='tree' and stage=='done' and g['parent'] in p.TRIAL:
                data=p.learn.unpack(g,root)
                if data is not None:
                    keep=data['keep'];ok=data['original']>0
                    gate_readout.append(dict(parent=g['parent'],field=g['field'],sizes=keep.sum(1).tolist(),
                        gain=int(((~ok[:,0])&(ok&keep).any(1)).sum()),harm=int((ok[:,0]&(~ok&keep).any(1)).sum()),
                        numerical_faults=sum(not r['numerical_ok']for r in g['rows'])))
            if tag=='rescue' and g['parent'] in (18608,18609) and g['field']==0:
                base=g['rows'][0]
                diagnoses.append(dict(parent=g['parent'],bend=g['mission']['bend'],layout=g['mission']['layout'],
                    material=g['material']['name'],kept=base['qualified'],changed=sum(
                    t['ctrl_hash']!=base['ctrl_hash']for t in g['rows'][1:]),
                    alternative_passes=[t['variant']for t in g['rows'][1:]if t['qualified']],
                    all_pass=[t['variant']for t in g['rows']if t['all_pass']],source=k,trace=g['digest']))
            if tag=='probe'and g['parent']==18656:
                telemetry[g['material']['name']]=dict(physical=g['physical'],first_event=g['rows'][0]['event'],
                    before=g['rows'][0]['before_probe'],passed=sum(r['qualified']for r in g['rows']),
                    delivered_actions=len({r['ctrl_hash']for r in g['rows']}),source=k)
            for r in g['rows']:
                check(sha(root/(r['saved_as']+'.npz'))==r['trajectory_sha256'],'trajectory')
                check(sha(root/(r['variant']+'-r9.npz'))==r['r9_trace'],'action')
                verified+=1
                if tag=='tree' and g['parent']==18704 and g['field']==1:
                    first.append({a:r[a]for a in ['variant','event','decision','consumed','ctrl_hash','qualified','all_pass','stop',
                              'unverified_lifts','r9_adjusted','slip_per_m','actual_T','trajectory_sha256']})
    return dict(source=REV,registry=seal,formal=False,at=status['at'],snapshot_end=now(),phase=latest['phase'],
           jobs=len(rows),maximum=boundary['positions'],counts=dict(by_stage),done_by_group=dict(done),
           verified_positions=physics,active_leases_by_group=dict(running),peak_seen=high['high_water'],
           sampled_load=latest['load'],free_gib=latest['free_gib'],holds=latest['holds'],issues=latest['issues'],
           upload_issues=latest['upload_issues'],released_jobs=sum(bool(i.get('assets'))for i in tasks.values()),
           matched_files=written,checked_rows=verified,physical_rows_by_group=dict(fields),
           early_training_fields=gate_readout,examples_rescue=diagnoses,probe=telemetry,example=first,deadline=None,kill_on_conversation_end=False,wall_deadline_enabled=False)
if __name__=='__main__':print(json.dumps(snapshot(),indent=1,ensure_ascii=False))
