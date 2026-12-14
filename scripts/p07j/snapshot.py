"""One PC-side read. Compact J7 receipts only, no raw trajectories or weights."""
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT/'results/terrain_memory/p07j'
REPO = 'kaiwen123-yang/MCP-RL'
SOURCES = {
    'grid': '18f75006b39a25fac46bafabd0a1485c57631ddc',
    'feedback': '121ee7ec79fa337566346396ad3f579b55d41a43'
}
REMOTE = r"""
import json,hashlib,subprocess,os
from pathlib import Path
from datetime import datetime,timezone,timedelta
base=Path('/root/autodl-tmp')
jobs=base/'MCP-RL-w61-joint/work/w61/pool/jobs'
release=base/'P04-release-20261212-d57'
def get(f):
 return json.loads(f.read_bytes())
def sha(f):
 return hashlib.sha256(f.read_bytes()).hexdigest()
def fields(d,names):
 return {k:d.get(k) for k in names.split() if k in d}
def process(pid):
 p=Path('/proc')/str(pid)
 if not p.exists():return {}
 try:
  v=(p/'stat').read_text().split()
  return dict(pid=pid,cpu_seconds=(int(v[13])+int(v[14]))/os.sysconf('SC_CLK_TCK'),
              rss_MiB=round(int(v[23])*os.sysconf('SC_PAGE_SIZE')/2**20,1))
 except FileNotFoundError:return {}
tz=timezone(timedelta(hours=8))
result=dict(at=datetime.now(tz).isoformat(timespec='seconds'),queues={},jobs={},delivery={})
sessions=subprocess.check_output(['tmux','list-sessions','-F','#S'],text=True).splitlines()
result['tmux']=[s for s in sessions if s.startswith('p07j-') or s=='p04-delivery']
delivery=get(release/'delivery.json')
result['delivery'].update(service_update=delivery['at'],issues={k:v for k,v in delivery['issues'].items() if k.startswith('P04-dev-J7-')})
for line,source in sources.items():
 root=base/('MCP-RL-p04-'+source[:12])
 assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()==source
 out=root/'work/p04'
 q=out/('p07j-'+line)
 plan=get(q/'plan.json')
 status=get(q/'status.json')
 assert status['source']==plan['source']==source and status['plan_sha']==sha(q/'plan.json')
 result['queues'][line]=dict(root=str(out),source=source,sha=plan['sha'],lanes=plan['lanes'],
     **fields(status,'plan_sha active done issues held outcome free_gib updated finished'))
 for cfg in plan['jobs']:
  k=cfg['domain']['id']
  folder=out/k
  labels=[card+'-'+arm for arm,cards in cfg['batches'] for card in cards]
  assert len(labels)==len(set(labels))==cfg['planned'] and k not in result['jobs']
  item=result['jobs'][k]=dict(line=line,parent=cfg['parent'],labels=labels,
       domain=fields(cfg['domain'],'route medium tier specimen hard_mu load_kg load_offset_body_m'),
       queue=status['rows'][k]['state'],rows={})
  f=jobs/(k+'.json')
  if not f.is_file():continue
  j=get(f)
  assert j['job']==k and j['runtime']==str(root) and (out/(k+'.issued')).read_text().strip()==source
  assert j['demand']['gpu_mib']==0 and j['deadline'] is None and not j['kill_on_conversation_end']
  assert j['command'][1:]==['-B','-u','-m','p07j.run',line,str(cfg['parent'])]
  item.update(fields(j,'state exit_code pid demand slots started ended registered owner_pid'))
  item.update(process=process(j.get('pid')),lease_sha=sha(f))
  terminal=j['state']=='ended'
  record=folder/('result.json' if terminal else 'status.json')
  if not record.exists():continue
  d=get(record)
  assert d['id']==k and set(d['rows'])<=set(labels) and d['planned']==len(labels)
  item.update(fields(d,'active status error blocked unissued successes common_plant_steps branch_steps reason score_errors'))
  if terminal:
   assert d['source']==source and len(d['rows'])+d['unissued']==len(labels)
   item['result_sha']=sha(record)
  if (folder/'parent.json').is_file():
   item['parent_sha']=sha(folder/'parent.json')
   parent=get(folder/'parent.json')
   item['entry']=fields(parent,'notice_tick entry pre200_moving directed_pre200_min_m_s directed_pre200_mean_m_s material_mask')
  active=folder/(d.get('active') or 'approach')
  if not terminal:
   if (active/'live.json').is_file():
    live=get(active/'live.json')
    item['live']=dict(**fields(live,'steps physical_s decisions material_events'),worker=process(live['pid']))
   log=active/'w55-f/j7-actual.jsonl'
   if log.is_file():
    trace=[json.loads(s) for s in log.read_bytes().splitlines(keepends=True) if s.endswith(b'\n')]
    item['live_feedback']=dict(writes=len(trace),changed=sum(t['selected']!=0 for t in trace),
            disagree=sum(t['two']!=t['one'] for t in trace),matched=sum(t['preview'] for t in trace),
            fallback=sum(t['fallback'] is not None for t in trace))
  m=folder/'measures.json'
  measures=get(m) if m.is_file() else {}
  if m.is_file() and terminal:assert d['measures_sha']==sha(m)
  item['score_errors']=measures.get('errors',{})
  for name,v in d['rows'].items():
   r=item['rows'][name]=fields(v,'completed success stop failure_class technical_error steps ticks clock_sha256 hard_verified port_verified applied_ticks mapped_ticks applied_margin_rad prewrite_refusal policy_force_verified')
   if v.get('technical_error') and (folder/(name+'.error')).exists():
    r['error']=(folder/(name+'.error')).read_text()[-1200:]
   r['hold']=fields(v.get('hold_last200',{}),'observed measured_still reference_still actual_max_speed_m_s actual_max_rate_rad_s')
   if v.get('window'):
    r['window']=v['window']
    r['release_ms_from_entry']=2*(v['window'][1]-v['window'][0])
    if v.get('impact',{}).get('first_tick') is not None:
     r['first_brake_after_release_ms']=2*(v['impact']['first_tick']-v['window'][1])
   r['handover']=fields(v.get('clock_audit',{}),'confirmed incomplete failed_observed rebuilt_frames')
   r['impact']=fields(v.get('impact',{}),'changes verified first_tick')
   r['latency']=fields(v.get('latency',{}).get('all',{}).get('full',{}),'p50_ms p95_ms p99_ms')
   r['j7']=fields(v.get('j7',{}),'first_tick first_allowed exclude_soft soft_edits candidates_sha decisions disagreement changed fallback rejected verified applied')
   if name in measures.get('rows',{}):
    z=measures['rows'][name]
    assert z['receipt']==sha(folder/name/'result.json') and z['parent']==item['parent_sha']
    assert z['observed']==v['steps']
    r['metrics']=fields(z,'receipt post_single_N post_total_N post_4ms_Ns post_20ms_Ns post_work_J full_slip_m net_m post_J_m at_60cm_ms to_60cm_J worst_first4_Ns worst_first10_Ns')
    r['full_readback']=z['audit']['full']
    if line=='feedback' and z.get('handover'):
     r['events']=[dict(fields(ev,'order lift_ms confirmed_ms incomplete old_4ms_Ns old_peak_N'),old=ev['old']) for ev in z['handover']]
   if name in measures.get('pairs',{}):
    z=measures['pairs'][name]
    r['pair']=fields(z,'cut passed twin both_completed both_pass first_feedback_change')
    r['pair']['changes']={h:z['observed_differences'][h] for h in ('applied_ctrl','raw_fz','force') if h in z.get('observed_differences',{})}
   if name.startswith('hidden_hold-'):
    r['short_long_prefix']=fields(d.get('checks',{}).get(name.split('-',1)[1],{}),'covered matched observed_ticks passed')
  proof=release/'complete'/f.name
  if proof.is_file():
   delivered=get(proof)
   assert terminal and j['exit_code']==0 and delivered['source']==source and delivered['ticket_sha256']==sha(f)
   assert delivered['job']==k and delivered['assets']
   for a in delivered['assets']:
    assert a['source']==source and a['name'].startswith(k+'-') and a['state']=='uploaded'
    assert get(release/'proofs'/(a['name']+'.json'))==a
   item['assets']=delivered['assets']
print(json.dumps(result,allow_nan=False))
"""


def collect():
    remote = "export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES=''; /root/miniconda3/bin/python -B -"
    code = 'sources='+repr(SOURCES)+'\n'+REMOTE
    return json.loads(subprocess.check_output(['ssh','-T','autodl-d57',remote],input=code.encode()))


def save(path, data):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes(data.encode('utf8'))
    tmp.replace(path)


def export(path,rows):
    import io
    buf = io.StringIO()
    names = list(dict.fromkeys(k for row in rows for k in row))
    w = csv.DictWriter(buf,names,lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    save(path,buf.getvalue())


def verify_assets(z):
    seen = set()
    for j in z['jobs'].values():
        for a in j.get('assets',[]):
            assert a['id'] not in seen
            seen.add(a['id'])
            url = f"repos/{REPO}/releases/assets/{a['id']}"
            r = json.loads(subprocess.check_output(['gh','api',url]))
            assert all(a[k]==r[k] for k in ('name','size','id','state'))
            assert r['digest']=='sha256:'+a['sha256'] and r['browser_download_url']==a['url']
            a['local_api_verified'] = True
    return len(seen)


def rows(z):
    table = []
    for job,d in z['jobs'].items():
        for label in d['labels']:
            card,arm = label.split('-',1)
            r = d['rows'].get(label,{})
            state = d.get('state','pending')
            if d.get('status') in ('no_source','no_decision'):
                state = 'no_entry'
            elif r:
                state = ('technical' if r.get('technical_error') else 'refused' if r.get('prewrite_refusal')
                         else 'pass' if r.get('success') else 'task_unmet' if r.get('completed') else 'interrupted')
            elif d.get('active')==label and state=='running':
                state = 'active'
            elif state in ('ended','running'):
                state = 'unissued'
            record = dict(job=job,line=d['line'],parent=d['parent'],route=d['domain']['route'],
                          medium=d['domain']['medium'],mu=d['domain']['hard_mu'],load_kg=d['domain']['load_kg'],
                          card=card,arm=arm,role='reproduction' if arm=='twin' else 'science',
                          state=state,reason=r.get('stop') or r.get('failure_class') or d.get('reason'))
            record.update({k:r.get(k) for k in ('steps','success','completed','full_readback','hard_verified',
                         'port_verified','mapped_ticks','applied_ticks','applied_margin_rad')})
            record.update(r.get('hold',{}),**r.get('handover',{}))
            record.update(r.get('metrics',{}))
            record.update({'j7_'+k:v for k,v in r.get('j7',{}).items()})
            record.update(first_brake_after_release_ms=r.get('first_brake_after_release_ms'),
                          verified_brakes=r.get('impact',{}).get('verified'),
                          prefix_ok=r.get('pair',{}).get('passed'),prefix_ticks=r.get('pair',{}).get('cut'),
                          hold_prefix_ok=r.get('short_long_prefix',{}).get('passed'))
            table.append(record)
    return table


def attest(z):
    import hashlib
    code = (Path(__file__).parent/'readback.py').read_bytes().replace(b'\r\n',b'\n')
    seal = hashlib.sha256(code).hexdigest()
    cached = DEST/'readback.json'
    data = json.loads(cached.read_bytes()) if cached.is_file() else {}
    if data.get('auditor')!=seal:
        data = dict(auditor=seal,jobs={})
    todo = []
    jobs = data['jobs']
    for name,j in z['jobs'].items():
        prior = jobs.get(name,dict(branches={},pairs={}))
        pending = {}
        pairs = []
        for label,r in j['rows'].items():
            receipt = r.get('metrics',{}).get('receipt')
            if not receipt:
                continue
            if label in prior['branches']:
                assert receipt==prior['branches'][label]['receipt']
            else:
                pending[label] = receipt
            card,arm = label.split('-',1)
            left = 'base' if j['line']=='grid' else 'one'
            if arm!=left and label not in prior['pairs'] and card+'-'+left in j['rows']:
                pairs.append((card,left,arm))
        if pending or pairs:
            todo.append((name,z['queues'][j['line']]['root'],pending,pairs))
    if todo:
        remote = ("export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; "
                  "nice -n 15 /root/autodl-tmp/MCP-RL-p04-18f75006b39a/work/envs/d57/bin/python -B -")
        fresh = json.loads(subprocess.check_output(['ssh','-T','autodl-d57',remote],
                           input=('jobs_to_read='+repr(todo)+'\n').encode()+code))
        for name,d in fresh.items():
            old = jobs.setdefault(name,dict(branches={},pairs={}))
            old['branches'].update(d['branches'])
            old['pairs'].update(d['pairs'])
            old['errors'] = d['errors']
    for name,j in jobs.items():
        for label,b in j['branches'].items():
            if b.get('confirmation'):
                metrics = z['jobs'][name]['rows'][label]['metrics']
                for k in ('worst_first4_Ns','worst_first10_Ns'):
                    x,y = metrics[k],b['confirmation'][k]
                    assert x==y or abs(x-y)<1e-8
    save(cached,json.dumps(data,sort_keys=True,ensure_ascii=False,indent=1)+'\n')
    for name,d in jobs.items():
        if d.get('errors'):
            print(name,d['errors'])
    print('read back',sum(len(v['branches']) for v in jobs.values()),'branches',
          sum(len(v['pairs']) for v in jobs.values()),'pairs')
    return data


def main():
    z = collect()
    DEST.mkdir(exist_ok=True,parents=True)
    table = rows(z)
    assert len(table)==180 and sum(r['role']=='science' for r in table)==176
    z['delivery']['verified_assets'] = verify_assets(z)
    save(DEST/'snapshot.json',json.dumps(z,sort_keys=True,ensure_ascii=False,indent=1)+'\n')
    export(DEST/'positions.csv',table)
    event_rows = []
    for job,v in z['jobs'].items():
        for label,r in v['rows'].items():
            card,arm = label.split('-',1)
            for h in r.get('events',[]):
                wait = None if h['confirmed_ms'] is None else h['confirmed_ms']-h['lift_ms']
                event_rows.append(dict(job=job,parent=v['parent'],card=card,arm=arm,order=h['order'],
                     old_pair='-'.join(('FL','FR','RL','RR')[i] for i in h['old']),
                     lift_ms=h['lift_ms'],confirmed_ms=h['confirmed_ms'],duration_ms=wait,
                     incomplete=h['incomplete'],old_peak_N=h.get('old_peak_N'),old_4ms_Ns=h.get('old_4ms_Ns')))
    if event_rows:
        export(DEST/'feedback-events.csv',event_rows)
    attest(z)
    print(z['at'],z['tmux'],z['delivery'])
    for k,d in z['jobs'].items():
        if 'state' in d:
            print(k,d['state'],d.get('status'),d.get('active'),d.get('branch_steps'),
                  d.get('successes'),d.get('live_feedback'),list(d.get('score_errors',{})))


if __name__=='__main__':
    main()
