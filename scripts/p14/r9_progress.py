"""Explain admission conditions without touching the immutable R9 controller."""
from datetime import datetime
from .common import POOL, read, check
from . import r9
from p09.controller import ACTIVE

def status_detail(tasks, rows, live, now, external_hold=False):
    new=[k for k,t in tasks.items() if t['stage']=='new']
    last=max((v['ended'] for v in tasks.values() if v.get('ended')),default=None)
    age=(now-datetime.fromisoformat(live['at'])).total_seconds()
    eligible=[k for k in new if all(tasks[x]['stage']=='done' for x in rows[k]['needs'])]
    # Only describe admission. The controller also resolves conditional predecessors.
    reasons=[]
    load=live.get('load') or {}
    free=live['free_gib']
    if age>120:reasons.append('snapshot_stale')
    if live.get('holds') or external_hold:reasons.append('hold')
    if live.get('upload_backlog_gib',0)>r9.PENDING_GIB:reasons.append('publish_backlog')
    if free<r9.FREE_GIB:reasons.append('disk')
    if load.get('cores',0)>=21.6:reasons.append('cpu')
    if load.get('io',0)>=8:reasons.append('io')
    if load.get('throttled',0):reasons.append('cpu_throttled')
    active=sum(v['stage'] in ACTIVE for v in tasks.values())
    # A terminal controller no longer emits heartbeats. Snapshot age is
    # still shown, but must not obscure a finished or failed experiment.
    if live.get('finished') and live['phase'] in ('complete','inspect') and not active and not new:
        state=live['phase']
        reasons=[]
    elif age>120:state='stale'
    elif live['phase']!='running':state=live['phase']
    elif any(v['stage']=='running' for v in tasks.values()):state='computing'
    elif active:state='lease_pending'
    elif new and reasons:state='waiting_admission'
    elif new and not eligible:state='waiting_dependencies'
    elif new:state='awaiting_dispatch'
    else:state='settling'
    return dict(activity=state,admission_limits=reasons,free_GiB=free,minimum_GiB=r9.FREE_GIB,
        shortfall_GiB=round(max(0.,r9.FREE_GIB-free),2),last_finish=last,
        idle_since_last_finish_s=max(0,round((now-datetime.fromisoformat(last)).total_seconds())) if last and not active and new else None,
        new_with_explicit_dependencies_done=len(eligible),snapshot_age_s=round(age,1),
        unissued_positions=sum(rows[k]['positions'] for k in new),active_jobs=active)

def inspect(directory, source):
    doc=read(directory/'status.json')
    live=read(directory/'latest.json')
    rows,seal=r9.load()
    check(doc['registry']==live['registry']==seal and doc['source']==live['source']==source
          and set(doc['tasks'])==set(rows),'R9 status identity')
    return status_detail(doc['tasks'],rows,live,datetime.now().astimezone(),(POOL.parent/'P13-HOLD').exists())

def annotate_eta(report,detail):
    """If resources block further starts, quote time from readmission, never from now."""
    report['admission']=detail
    paused=(detail['activity'] in ('waiting_admission','stale','waiting_dependencies') or
            ('disk' in detail['admission_limits'] and detail['unissued_positions']>0))
    report['time_origin']='after_admission' if paused else 'snapshot'
    if paused:
        report['assumption']='No fixed finish while dispatch is blocked. Durations assume the resource shortage has cleared.'
    return paused
