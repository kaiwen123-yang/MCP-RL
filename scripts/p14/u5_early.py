"""Signed evidence for the first three numbered U5 training parents only."""
from .common import *
from . import u5 as m,j2,information_bounds
from .motion_export import SOURCES,OUT,write
import numpy as np,hashlib

REV='e0b6623e1040e32f9893a513af50727c6b46f56b'
ROOT5=BASE/('MCP-RL-p04-'+REV[:12])/'work/p04'
PREFIX=range(14928,14931)


def prior(i):
    key=m.panel(i)
    ack=read(ROOT5/m.LABEL/'accepted'/(key+'.json'))
    check(i in m.TRAIN and ack['source']==REV and ack['result']==sha(ROOT5/key/'result.json')
          and ack['lease']==sha(POOL/(key+'.json')),'U5 source')
    data=j2.signed(ROOT5,REV,key)
    check(data['state']==sha(ROOT5/key/'integration.npz')and data['parent']==i,'entry')
    return data


def original(parent,h,arm):
    group=parent['groups'][h];i=parent['parent']
    row=next(r for r in group['rows']if r['key']==arm);k=m.panel(i)
    file=ROOT5/k/('field-'+str(h))/(row['saved_as']+'.npz')
    check(sha(file)==row['trajectory_sha256'],'motion signature')
    with np.load(file)as d:
        state,cmd,lifts,checks,ref,estimate,force,act=(d[t]for t in ('state','command','lifts','checks','ref','estimate','loads','events'))
        check(int(d['stride'])==5 and len(cmd)==row['ticks']==len(checks)and len(state)==(len(cmd)+4)//5,'cadence')
    check(hashlib.sha256(cmd.tobytes()).hexdigest()==row['ctrl_hash'],'actual commands')
    check(int(np.count_nonzero(lifts[:,7]==0))==row['unverified_lifts'],'test labels')
    slip=np.cumsum(checks[:,5].astype('f8'))
    check(abs(slip[-1]-row['slip_m'])<1e-5,'slip')
    return dict(row=row,job=k,state=state,command=cmd,lifts=lifts,checks=checks,ref=ref,estimate=estimate,
        loads=force,events=act,slip=slip,source=REV,asset=[])


def schedule(x,ret):
    f=int(x[99]);risk=any(x[pos+4+f]>15. and x[pos+39+f]>.12 for pos in (100,148))
    score=np.array([(.06 if k%2==int(risk)else 0.)-.012*(k>=2)-.006*(k>=4)for k in range(6)])
    return [int(m.table.recover(score/.025,ret,level))for level in (0,1,2)]


def audit():
    records=[];menus=[];exposures=[];opp=[];classes=[];minimal=[];manifest=[];states=set()
    plant,_=m.motion.w2.m_speed.plant()
    for i in PREFIX:
        p=prior(i);key=m.panel(i)
        check(p['state']not in states,'distinct');states.add(p['state'])
        sources=[]
        for h,t in enumerate(p['groups']):
            rows,v=m.block_reader(ROOT5,i,h,t)
            X,Y,C,U,L,S=v
            mapping={}
            for r in rows:
                log=original(p,h,r['key']);mapping[r['key']]=log
                g=r['terminal_geometry']
                stop=plant.body(plant.geom_bodyid[g]).name if g>0 else ''
                select=['parent','field','profile','key','speed','pre','assigned_post','ctrl_hash','trajectory_sha256',
                    'event','decision','consumed','first_difference','first_unloading','first_probe','first_adjustment',
                    'probe_internal_ticks','balanced_ticks','peak_violation','peak_wrench_change','rho_saved_s',
                    'ticks','stop','qualified','completed','utility','work_J','slip_m','loaded15_m','progress_m','rmse',
                    'unverified_lifts','numerical_ok','on_time']
                records.append(dict(**{k:r[k]for k in select},source_job=key,body=stop,event_digest=t['digest']))
            for j in range(3):
                a=rows[6*j];mask=C[j,:,6]>.5;allowed=np.flatnonzero(mask).tolist()or [0]
                passed=np.flatnonzero(U[j]>0).tolist();candidate=schedule(X[j],C[j])
                if not L[j]:candidate=[0,0,0]
                pre=rows[6*j]['pre'];n=0
                for b in range(6):
                    r=rows[6*j+b]
                    check(bool(U[j,b]>0)==r['qualified'],'strict')
                    n+=int(r['qualified']and b in allowed)
                menus.append(dict(parent=i,profile=a['profile'],pre=pre,allowed=allowed,passed=passed,valid=bool(L[j]),
                    any_success=bool(passed),all_success=len(passed)==6,accepted_success=n,exclusion=bool(passed)and n==0,
                    baseline_passed=a['qualified'],baseline_excluded=bool(a['qualified']and 0 not in allowed),
                    rule_proposals=candidate,values=[float(U[j,b])for b in candidate],wrench=C[j,0,:6].tolist(),
                    feedback=C[j,:,7].tolist(),event=a['event'],decision=a['decision'],base_lift=a['first_unloading'],
                    base_wait_ms=2*(a['first_unloading']-a['decision']) if a['decision']>=0 and a['first_unloading']>=0 else None,
                    best=float(U[j].max()),best_allowed=float(np.max(U[j,allowed]))))
            for first,other in [(6,0),(12,6),(12,0)]:
                a=rows[first];b=rows[other]
                l,r=mapping[a['key']],mapping[b['key']]
                check(a['before_packet']==b['before_packet']and a['event']==b['event'],'common cause')
                n=min(a['ticks'],b['ticks'])
                diff=np.flatnonzero((l['command'][:n]!=r['command'][:n]).any(1))
                rec=dict(parent=i,profile=a['profile'],pre=a['pre'],prior=b['pre'],event=a['event'],
                    active_ticks=a['probe_internal_ticks'],pulse_planned_Ns=a['probe_planned_Ns'],
                    first_command=int(diff[0])if len(diff)else None,natural_exposure=rows[0]['contact_response'].get('exposed'),
                    input_changed=bool(np.any(X[first//6,100:196]!=X[other//6,100:196])),
                    net_strict=int(a['qualified'])-int(b['qualified']))
                for k in ['requested_6ms_N','forward_6ms_N','normal_6ms_N','prior_interval_forward_N','inferred_forward_N','slip_6ms_m']:
                    if k in a['contact_response'] and k in b['contact_response']:rec['delta_'+k]=a['contact_response'][k]-b['contact_response'][k]
                exposures.append(rec)
            sources.append(t['digest'])
        manifest.append(dict(parent=i,job=key,entry=p['state'],accepted=sha(ROOT5/m.LABEL/'accepted'/(key+'.json')),
                         result=sha(ROOT5/key/'result.json'),fields=sources))
        def branch(i,h):return m.block_reader(ROOT5,i,h,p['groups'][h])
        q,b=information_bounds.analyze(i,branch,minimal)
        opp.extend(q);classes.extend(b)
    check(len(records)==216 and len(menus)==36 and len(exposures)==36,'prefix')
    for name,data in [('trajectories',records),('screen',menus),('stimulus',exposures),('values',opp),('classes',classes)]:
        write('u5/early/'+name+'.csv',data)
    put(OUT/'u5/early/receipts.json',dict(revision=REV,selection='training parents 14928..14930, outcome-aware case study',
                                  parents=manifest,status='signed local, not campaign signoff',data=minimal))
    print('cases',len(records),'strict',sum(q['qualified']for q in records),'excluded',sum(q['exclusion']for q in menus),
          'discarded nominal',sum(q['baseline_excluded']for q in menus))
    return records,menus,exposures


def guard_series():
    parent=prior(14928)
    rows=[]
    for name in ('p0_k0','p0_k4'):
        v=original(parent,1,name);r=v['row']
        part=slice(1800,1871)
        rows.append(dict(program=name,first_lift=r['first_unloading'],decision=r['decision'],event=r['event'],
                   actual=np.round(v['loads'][part].astype(float),3).tolist(),estimate=np.round(v['estimate'][part,4:8].astype(float),3).tolist(),
                   command=v['command'][part].tolist(),hash=r['trajectory_sha256']))
    diff=np.flatnonzero(np.any(np.array(rows[0]['command'])!=np.array(rows[1]['command']),axis=1))
    for row in rows:row.pop('command')
    check(1800+diff[0]==1828 and rows[0]['first_lift']==1835 and rows[1]['first_lift']==1846,'guard case')
    put(OUT/'u5/early/guard.json',dict(start=1800,difference=int(1800+diff[0]),paths=rows,unit='N',step_ms=2))


if __name__=='__main__':
    audit();guard_series()
