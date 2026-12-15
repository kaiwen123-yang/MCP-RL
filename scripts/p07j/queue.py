"""One single-writer tmux queue per J7 line. No redispatch on stale observations."""
from pathlib import Path
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from p02x.resident import ROOT, POOL, FLAGS, put, read, head
from p04.native_review import sha, check
from .design import key, spec, manifest, digest

REV = head()
OUT = ROOT/'work/p04'
JOBS = POOL/'jobs'
SEALS = {'grid': '53a7c41cc64786017b614e0a986e93a950b107f076215cecb1a0fac466d95b91',
         'feedback': 'b5955874ef6a334c58e5ec559d0438f59630bcf6fb770b75932aac9f131efaf0'}


def observe(line, i, r, proc):
    job = key(line, i)
    f = JOBS/(job+'.json')
    issued = OUT/(job+'.issued')
    if not f.exists():
        if r['state'] == 'submitted' and proc and proc.poll() is None:
            return
        check(r['state']=='pending' and not issued.exists(), 'lost launch; inspect manually')
        return
    q = read(f)
    check(q['job']==job and q['runtime']==str(ROOT) and issued.read_text().strip()==REV
          and q['command'][1:]==['-B','-u','-m','p07j.run',line,str(i)], 'foreign ticket')
    r.update(state=q['state'], pid=q.get('pid'), started=q.get('started'))
    s = OUT/job/'status.json'
    if s.is_file():
        row = read(s)
        r.update(status=row['status'], active=row.get('active'), steps=row.get('branch_steps',0),
                 recorded=len(row['rows']), successes=row.get('successes',0))
    if q['state']!='ended':
        check(Path('/proc', str(q['owner_pid'])).exists(), 'lost W61 owner')
        return
    check(q['exit_code']==0, 'nonzero worker exit')
    receipt = OUT/job/'result.json'
    v = read(receipt)
    check(v['id']==job and v['source']==REV and v['planned']==r['planned']==len(v['rows'])+v['unissued'],
          'receipt or denominator drift')
    r.update(state='done', ended=q['ended'], result_sha=sha(receipt), ticket_sha=sha(f),
             unissued=v['unissued'], active=None, status=v['status'], reason=v.get('reason'))
    check(not v['blocked'], 'isolated '+v['status'])


def main(line):
    check(os.getenv('TMUX') and os.getenv('CODEX_HOOK')=='0' and os.getenv('CUDA_VISIBLE_DEVICES')==''
          and ROOT.name=='MCP-RL-p04-'+REV[:12], 'frozen CPU-only tmux')
    lock = (POOL/f'p07j-{line}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(digest(line)==SEALS[line], 'manifest drift')
    folder = OUT/('p07j-'+line)
    folder.mkdir(exist_ok=True)
    reg, path = folder/'plan.json', folder/'status.json'
    plan = dict(manifest(line), source=REV, sha=SEALS[line], **FLAGS)
    if not reg.exists():
        put(reg,plan)
    check(read(reg)==json.loads(json.dumps(plan)), 'plan drift')
    rows = {key(line,i):dict(state='pending', planned=spec(line,i)['planned']) for i in plan['order']}
    d = read(path) if path.exists() else dict(source=REV, plan_sha=sha(reg), rows=rows, **FLAGS)
    check(d['plan_sha']==sha(reg) and set(d['rows'])==set(rows), 'binding drift')
    rows = d['rows']
    children = {}
    while True:
        for p in children.values():
            p.poll()
        for i in plan['order']:
            r = rows[key(line,i)]
            if r['state'] in ('done','inspect'):
                continue
            try:
                observe(line,i,r,children.get(i))
            except Exception as exc:
                r.update(state='inspect', error=repr(exc))
        issues = [k for k,r in rows.items() if r['state']=='inspect']
        busy = sum(r['state'] in ('submitted','waiting','running') for r in rows.values())
        free = shutil.disk_usage(OUT).free/2**30
        held = (folder/'HOLD').exists() or free < 90
        # Preserve other lines on quarantine. W61 samples CPU, RAM, I/O and scratch before each grant.
        for i in plan['order']:
            if held or issues or busy>=plan['lanes']:
                break
            job = key(line,i)
            r = rows[job]
            if r['state']!='pending':
                continue
            check(not (JOBS/(job+'.json')).exists() and not (OUT/job).exists() and
                  not any(ROOT.parent.glob('MCP-RL-p04-*/work/p04/'+job+'.issued')), 'occupied identity')
            cmd = ['bash','scripts/p04/launch.sh',job,*map(str,plan['resources']),'p07j.run',line,str(i)]
            r.update(state='submitted',submitted=time.time())
            put(path,d)
            children[i] = subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, P04_SHA=REV,
                                               CODEX_HOOK='0',CUDA_VISIBLE_DEVICES=''))
            print(job,children[i].pid,flush=True)
            busy += 1
        d.update(updated=time.time(), active=busy, free_gib=round(free,2), held=held,
                 done=sum(r['state']=='done' for r in rows.values()), issues=issues)
        if not busy and (issues or d['done']==len(rows)):
            put(path,dict(d,finished=time.time(),outcome='inspect' if issues else 'complete'))
            return
        put(path,d)
        time.sleep(12)


if __name__=='__main__':
    main(sys.argv[1])
