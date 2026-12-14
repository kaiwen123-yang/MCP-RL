"""Diagnostic on archived 5 kHz forces. Do not infer the cause of a peak from its name."""
from night_native import cmd,dst
import csv,subprocess,json
items=[r for r in csv.DictReader((dst/'native.csv').open(encoding='utf8')) if r['phase']in ('I','A')and r['success']=='1']
src=r'''
import numpy as np,hashlib,json
from pathlib import Path as P
events=[];curve=[]
for m in data:
    f=P('/root/autodl-tmp')/m['source']
    assert hashlib.sha256((f/'result.json').read_bytes()).hexdigest()==m['sha256']
    r=json.loads((f/'result.json').read_bytes())
    assert hashlib.sha256((f/'signals.npz').read_bytes()).hexdigest()==r['clock_sha256']
    with np.load(f/'signals.npz')as z:y=z['raw_fz'].astype(float)
    a,b=r['window'];off=10*(b-a)
    i,foot=np.unravel_index(y[off:].argmax(),y[off:].shape);i+=off
    assert abs(y[i,foot]-float(m['post_peak_N']))<1e-6
    row={k:m[k]for k in ('phase','parent','card','arm','medium','route','post_peak_N','post_peak_ms','sha256')}
    row.update(foot=['FL','FR','RL','RR'][foot],active_1N=int((y[i]>1).sum()),min_previous40_N=float(y[max(0,i-200):i+1,foot].min()))
    for th in (1,5,10):
        before=np.flatnonzero(y[:i,foot]<=th)
        start=int(before[-1]+1) if len(before) else 0
        row['start%d_ms'%th]=round((start+1-off)/5,2)
        row['span%d_ms'%th]=round((i-start)/5,2)
    # A one-sample force dip is not enough to certify a new contact.
    for th in (1,5,10):
        high=y>th
        mask=high[:,foot]
        first=i-int(round(row['span%d_ms'%th]*5))
        prev=np.flatnonzero(mask[:first])
        row['gap%d_ms'%th]=round((first-(int(prev[-1])+1 if len(prev)else 0))/5,2)
        maxima=[];supports=[];events_seen=0
        for j in range(4):
            boundaries=np.flatnonzero(np.diff(np.r_[False,high[:,j],False].astype(int))).reshape(-1,2)
            last=0
            for left,right in boundaries:
                if left>=off and left-last>=100:
                    maxima.append(y[left:min(len(y),left+50),j].max())
                    events_seen+=1
                if right>max(off,left+200):
                    supports.append(y[max(off,left+200):right,j].max())
                last=right
        row['touch%d_count'%th]=events_seen
        row['touch%d_N'%th]=float(max(maxima)) if maxima else None
        row['support%d_N'%th]=float(max(supports)) if supports else None
    t=y[off:,foot];pos=i-off
    for w in (4,20):
        span=5*w
        cum=np.cumsum(np.r_[0,t])
        rolling=(cum[span:]-cum[:-span])*.0002
        left=max(0,min(pos-span//2,len(t)-span))
        row['center%d_Ns'%w]=float(rolling[left])
        row['foot_max%d_Ns'%w]=float(rolling.max())
        row['foot_max%d_start_ms'%w]=int(rolling.argmax())/5
    if m['phase']=='A' and m['parent']=='93' and m['card']=='short_brake' and m['arm'] in ('early_fixed','early'):
        assert foot==0
        for t0 in range(5*1880,5*2020):
            curve.append([m['arm'],(t0+1)/5,*y[off+t0].tolist()])
        for w in [4,20]:
            cum=np.cumsum(np.r_[0,t[5*1880:5*2000]])
            val=(cum[5*w:]-cum[:-5*w])*.0002
            row['same_window%d_Ns'%w]=float(val.max())
    events.append(row)
print(json.dumps([events,curve],allow_nan=False))
'''
if __name__=='__main__':
    rows,curve=json.loads(subprocess.check_output(['ssh','-T','-o','BatchMode=yes','autodl-d57',cmd],input=('data='+repr(items)+'\n'+src).encode()))
    with (dst/'peak-context.csv').open('w',encoding='utf8',newline='')as stream:
        w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for d in rows for k in d)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    with (dst/'93-force.csv').open('w',encoding='utf8',newline='')as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow(['arm','ms','FL_N','FR_N','RL_N','RR_N'])
        w.writerows(curve)
    print(len(rows),'peaks',len(curve),'in 93 window')
