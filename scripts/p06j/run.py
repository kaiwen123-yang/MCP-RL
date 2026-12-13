"""Only called under a single CPU W61 lease in a frozen tree."""
import os,sys,traceback,json
from pathlib import Path
from p02x.resident import ROOT,POOL,put,read,head
from .plan import spec,key,ORDER,PINS,CARDS,ARMS
from p04.native_review import sha,check

def start(stage,i):
    name=key(stage,i)
    check(((stage,i) in ORDER[1:] or (stage,i)==('live',72)) and os.environ.get('W61_SLOTS') and os.environ.get('CODEX_HOOK')=='0','W61 only')
    cpus=os.sched_getaffinity(0)
    os.sched_setaffinity(0,{min(cpus)})
    rev=head();out=ROOT/'work/p04'/name
    check(ROOT.name=='MCP-RL-p04-'+rev[:12] and (out.parent/(name+'.issued')).read_text().strip()==rev,'identity')
    out.mkdir(exist_ok=False)
    cfg=spec('cal' if stage=='live' else stage,i);d=None
    if stage=='live':
        cfg['domain']['id']=name
        cfg.update(stage=stage,protocol='P04-dev-J6-live',reference='pilot',arms=['lf'],
            batches=[('lf',['short_brake'])],planned=1)
    try:
        from p04 import xdr_world as x
        x.load_modules()
        x.torch.set_num_threads(1)  # R11 sets the interop limit once during construction.
        from .control import Combined,configure
        from .audit import readback,compare
        from p04.closed_audit import native
        if cfg['reference']=='pilot':
            t=read(POOL/'jobs'/(key('cal',72)+'.json'))
            check(t['state']=='ended' and not t['exit_code'],'pilot missing')
            cfg['reference']=str(Path(t['runtime'])/'work/p04'/t['job'])
            ref=Path(cfg['reference'])
            check(sha(ref/'result.json')=='018eed07dd3e9ee0c967276e3610cf7fbbe5f2b2912462b56000352143903b2c'
                and sha(ref/'short_brake-pd9/result.json')=='8ea081477fe13070c91559a0eb3c104bdf164e382cbf00a2fefa8f152386cebe'
                and not (ref/'short_brake-lf/raw-result.json').exists(),'pilot baseline pin')
        previous=Path(cfg['reference']) if cfg['reference'] else None
        if i in PINS:check(sha(previous/'result.json')==PINS[i],'archived reference changed')
        put(out/'allocation.json',cfg)
        def verify(status,folder,arm,card,row):
            if row.get('stop') and row['stop'] not in x.KNOWN:return 'unknown_interruption'
            if row.get('hold_violation') or row.get('unbound_lift_ticks'):return 'authorization_failure'
            if row.get('completed') and not (row['hard_verified'] and row['port_verified']):return 'command_failure'
            if card=='hidden_hold' and ('short_brake-'+arm) in status['rows']:
                common=x.same_estimator(folder,arm)
                status['checks'][arm]=common
                if common['matched'] is False:return 'premature_divergence'
        d=x.p.execute(cfg,out,control=Combined,setup=x.dr.build,select=x.select,configure=configure,verify=verify)
        d['entry_qualified']=bool((out/'entry-check.json').is_file() and read(out/'entry-check.json')['qualified'])
        d['readback']={};d['paired']={};d['reused']={}
        if d['status']=='complete':
            check(len(d['rows'])==cfg['planned'] and d['entry_qualified'],'coverage')
            paths={}
            for label,row in d['rows'].items():
                folder=out/label;paths[label]=folder
                check(sha(folder/'j6-clock.npz')==row['online']['sha'],'causal packet ledger')
                d['readback'][label]=readback(folder)
            if previous:
                check(read(previous/'parent.json')['stamp']==read(out/'parent.json')['stamp'],'prior parent')
                for card in (['short_brake'] if stage=='live' else CARDS):
                    for arm in (['pd9','student'] if i in PINS else ['pd9','lf']):
                        label=card+'-'+arm
                        if label in paths:continue
                        orig=label if i==72 else card+'-ppo_'+arm+'_prep'
                        source=previous
                        if i==72 and arm=='lf':
                            t=read(POOL/'jobs'/(key('live',72)+'.json'))
                            source=Path(t['runtime'])/'work/p04'/t['job']
                            check(read(source/'result.json')['pilot_verified'] and read(source/'parent.json')['stamp']==read(out/'parent.json')['stamp'],'LF pilot source')
                        paths[label]=source/orig
                        old=read(paths[label]/'result.json')
                        check(sha(paths[label]/'signals.npz')==old['clock_sha256'],'prior raw signal')
                        d['reused'][label]=dict(path=str(paths[label]),sha=sha(paths[label]/'result.json'),success=old['success'],
                            stop=old.get('stop'),completed=old['completed'])
            for card in CARDS:
                for left,right in (('pd9','lf'),('student','lf'),('lf','later'),('wirepd','wirelf'),
                                   ('wirestudent','wirelf'),('wirelf','wireblend'),('lf','wirelf')):
                    a,b=[card+'-'+u for u in (left,right)]
                    if a in paths and b in paths:d['paired'][card+'-'+left+'-'+right]=compare(paths[a],paths[b])
            d['blocked']=False
            if stage=='live':
                d['readback']['short_brake-pd9']=readback(paths['short_brake-pd9'])
                z=d['paired']['short_brake-pd9-lf'];r=d['rows']['short_brake-lf']
                d['pilot_verified']=bool(z.get('joint_command_changed') and z.get('ground_response_changed') and
                    z['estimate']['first_ms'] is not None and all(v['full'] and v['loaded'] and v['policy']['actor_replayed']
                        and v['transfer']['active_applied'] for v in d['readback'].values()) and
                    r['clock_audit']['rebuilt_frames']==2250 and r['changed_force_inputs'] and
                    r['model']['binding']['parameters']==72679405)
                d['blocked']=not d['pilot_verified']
        else:
            d['blocked']=not (d['status'] in ('no_source','no_decision') and
                    d.get('reason') in (x.KNOWN|{'no registered entry'}) and stage!='live' and i not in PINS)
        d=json.loads(json.dumps(d,default=native,allow_nan=False))
    except Exception:
        error=traceback.format_exc()
        d=read(out/'status.json') if (out/'status.json').exists() else dict(id=name,spec=cfg,planned=cfg['planned'],rows={})
        d.update(blocked=True,status='technical_error',error=error)
        print(error,flush=True)
    d.update(source=rev,unissued=cfg['planned']-len(d['rows']),cpu=sorted(os.sched_getaffinity(0)),gpu=0)
    put(out/'result.json',d);put(out/'status.json',d)
    print(name,d['status'],d['blocked'],len(d['rows']),flush=True)
if __name__=='__main__':start(sys.argv[1],int(sys.argv[2]))
