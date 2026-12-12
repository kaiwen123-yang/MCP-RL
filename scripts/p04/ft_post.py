"""Bind a CPU latency and hard-negative analysis to each *complete* FT seed.
This finite reader is independent of the training queue. No selection on scores.
"""
from pathlib import Path
import fcntl,os,subprocess as sp,time
from p02x.resident import POOL,ROOT,head,put,read,FLAGS
from p02x.ladder import sha
BASE=ROOT.parent/'MCP-RL-p04-a27266098c02/work/p04'
J=POOL/'jobs'
D=ROOT/'work/p04/ft-readout'
REV=head()
def main():
    assert ROOT.name.endswith(REV[:12]) and os.getenv('TMUX') and os.getenv('CODEX_HOOK')=='0'
    D.mkdir(exist_ok=True)
    lk=(D/'lock').open('a');fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks={f'P04-dev-FT{a}-{s}':('p04.ft_'+a,str(s)) for s in (7651,7652,7653) for a in ('p1','timing')}
    doc=dict(source=REV,rows={k:dict(state='pending') for k in tasks},**FLAGS)
    procs={}
    while True:
        d=read(BASE/'ft-queue/status.json')
        assert d['source'].startswith('a27266098c02')
        busy=0
        for proc in procs.values():proc.poll()
        for k,(mod,seed) in tasks.items():
            r=doc['rows'][k]
            if r['state'] in ('done','blocked','reconcile'):continue
            ticket=J/(k+'.json')
            if ticket.exists():
                t=read(ticket);r.update(state=t['state'],pid=t.get('pid'))
                assert t['runtime']==str(ROOT) and t['command'][1:]==['-B','-u','-m',mod,seed]
                if t['state']=='ended':
                    f=D.parent/k/'summary.json'
                    r.update(state='done' if not t['exit_code'] and f.exists() else 'reconcile',
                             code=t['exit_code'],summary_sha=sha(f) if f.exists() else None)
                elif not Path('/proc',str(t['owner_pid'])).exists():r.update(state='reconcile',issue='orphan')
                else:busy+=1
            elif r['state']=='submitted':
                if k in procs and procs[k].poll() is None:busy+=1
                else:r['state']='reconcile'
        for k,(mod,seed) in tasks.items():
            r=doc['rows'][k]
            if r['state']!='pending':continue
            selected=[v for tag,v in d['rows'].items() if tag.endswith('-'+seed)]
            assert len(selected)==4
            if not all(v['state']=='done' for v in selected):
                if d.get('finished'):r.update(state='blocked',issue='incomplete weights')
                continue
            if any(v['state']=='reconcile' and tasks[j][0]==mod for j,v in doc['rows'].items()):
                r.update(state='blocked',issue='check prior readout first');continue
            if busy or (D/'HOLD').exists():continue
            assert not (D.parent/(k+'.issued')).exists() and not (J/(k+'.json')).exists()
            assert len({a['sampling'] for a in selected})==1
            r.update(state='submitted',submitted=time.time())
            put(D/'status.json',doc)
            cmd=['bash','scripts/p04/launch.sh',k,'1','5','0','1',mod,seed]
            procs[k]=sp.Popen(cmd,cwd=ROOT,env=dict(os.environ,CODEX_HOOK='0',P04_SHA=REV))
            print(k,procs[k].pid,flush=True);busy+=1
        doc.update(updated=time.time(),done=sum(r['state']=='done' for r in doc['rows'].values()))
        put(D/'status.json',doc)
        if all(r['state'] in ('done','reconcile','blocked') for r in doc['rows'].values()):break
        time.sleep(10)
if __name__=='__main__':main()
