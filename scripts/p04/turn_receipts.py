"""Reconcile P3 positions on D57. Only eligible floating-point rejections
can receive a single precision treatment. Refused siblings are never replayed.
"""
import fcntl,os,subprocess as sp,time,sys
from pathlib import Path
import numpy as np
from p02x.resident import POOL,ROOT,head,read,put,FLAGS
from p02x.ladder import sha
from p04 import native_precision as port,native_follow as follow
J=POOL/'jobs'
ROOTS=dict(P3=port.SOURCE.parents[2],P3U=follow.RECOVERY.parents[2],
           P3F=ROOT.parent/'MCP-RL-p04-b00998780cf2',audit=ROOT)
MODULES=dict(P3='native_p3',P3U='native_precision',P3F='native_follow',audit='native_precision_review')
PROC={}
OUT=ROOT/'work/p04/turn-queue'
def verify(x,msg):
    if not x:raise ValueError(msg)
def job(a,i):
    return f'P04-dev-{a}-{i:02d}' if a!='audit' else 'P04-dev-P3U-review'
def poll(a,i,launch=False):
    k=job(a,i)
    f=J/(k+'.json')
    root=ROOTS[a]
    mod='p04.'+MODULES[a]
    args=[] if a=='audit' else [str(i)]
    if not f.exists():
        if k in PROC:
            verify(PROC[k].poll() is None,'missing ticket after launch '+k)
            return
        if not launch:return
        rev=sp.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
        verify(root.name.endswith(rev[:12]) and not (root/'work/p04'/(k+'.issued')).exists(),'revision or issuance')
        cmd=['bash','scripts/p04/launch.sh',k,'1','4','0','6',mod,*args]
        PROC[k]=sp.Popen(cmd,cwd=root,env=dict(os.environ,CODEX_HOOK='0',P04_SHA=rev))
        print(k,PROC[k].pid,flush=True)
        return
    t=read(f)
    verify(t['job']==k and t['runtime']==str(root) and t['command'][1:]==['-B','-u','-m',mod,*args],'identity '+k)
    if t['state']!='ended':
        verify(Path('/proc',str(t['owner_pid'])).exists(),'dead owner '+k)
        return
    verify(t['exit_code']==0,'failed lease '+k)
    r=root/'work/p04'/a/f'parent-{i:02d}'/'result.json' if a!='audit' else root/'work/p04'/k/'summary.json'
    d=read(r)
    verify(d['id']==k,'receipt '+k)
    return d
def eligible(i):
    port.design(i)
    folder=port.SOURCE/f'parent-{i:02d}'
    d=read(folder/'result.json')
    u=port.mapped(folder/d['active'])[-1]
    bias=np.zeros(12);bias[[0,3]]=d['spec']['bias_rad']*np.array([1.,-1.])
    witness=follow.RECOVERY/'parent-03/xy_only_keep_yaw-guard/precision-rejected.json'
    box=np.array(read(witness)['bounds'])
    _,_,edits=port.encode(u,bias,box)
    verify(bool(edits),'no exact rejection')
    return edits
def progress(i,r):
    p=poll('P3',i)
    if not p:return
    r['original']=len(p['rows'])
    if p['status']!='reconcile':
        r['finished']=True;return
    r['port_change']=eligible(i)
    u=poll('P3U',i,True)
    if not u:return
    r['precision']=len(u['rows'])
    if u['unissued']:
        follow.design(i)
        f=poll('P3F',i,True)
        if not f:return
        r['siblings']=len(f['rows'])
        verify(f['unissued']==0,'unresolved P3F')
    r['finished']=True
def main():
    verify(os.getenv('TMUX') and os.getenv('CODEX_HOOK')=='0','tmux only')
    OUT.mkdir(exist_ok=True)
    lock=(OUT/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    d=dict(source=head(),parents={i:{} for i in range(8)},**FLAGS)
    while True:
        for proc in PROC.values():proc.poll()
        for i,r in d['parents'].items():
            if not r.get('finished'):
                try:progress(i,r)
                except Exception as exc:r.update(finished=True,review_needed=str(exc))
        if all(r.get('finished') for r in d['parents'].values()):
            result=poll('audit',0,True)
            if result:
                d.update(issued_positions=result['issued_positions'],issues=result['issues'],finished=time.time())
        put(OUT/'status.json',d)
        if 'finished' in d:break
        time.sleep(15)
if __name__=='__main__':main()
