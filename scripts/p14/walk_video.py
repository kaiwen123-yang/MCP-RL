"""Matched trajectory review from the signed W2 archive, without controller resimulation."""
from .common import ROOT,BASE,POOL,PUB,read,sha,put,check,revision,now
from . import w2,j2
from .evidence_video import draw_pair
import hashlib
import numpy as np

SOURCE='875877a5ea7a14d5138a6c47ecf9d6e350797fb0'
SRC=BASE/('MCP-RL-p04-'+SOURCE[:12])/'work/p04'


def track(i,profile,variant):
    g=list(w2.MATERIAL).index(profile)//12
    k=w2.job(i,g)
    record=j2.signed(SRC,SOURCE,k)
    row=next(r for r in record['rows']if r['variant']==variant and r['profile']==profile)
    file=SRC/k/(row['key']+'.npz')
    receipt=read(PUB/'complete'/(k+'.json'))
    check(receipt['source']==SOURCE and row['trajectory_sha256']==sha(file),'published trajectory')
    with np.load(file)as z:
        a,c,r,l,u=z['state'],z['checks'],z['ref'],z['lifts'],z['command']
        check(int(z['stride'])==5 and len(c)==row['ticks'] and len(a)==(len(c)+4)//5,'clock')
        check(hashlib.sha256(u.tobytes()).hexdigest()==row['ctrl_hash'],'commands')
    slip=np.cumsum(c[:,5].astype(float))
    check(abs(slip[-1]-row['slip_m'])<1.e-5 and int((l[:,7]==0).sum())==row['unverified_lifts'],'endpoint')
    return dict(state=a,lifts=l,checks=c,ref=r,slip=slip,row=row,job=k,source=SOURCE,
                asset=[v['id']for v in receipt['assets']])


def main():
    out=ROOT/'work/walk_media';out.mkdir(exist_ok=True)
    clips=[]
    for i,a,b in [(16277,'t1w','t1w'),(16277,'t4w','t4w'),(16294,'t1d','t1w'),(16279,'plain','plain')]:
        pair=(a==b)
        key=f'{i}-{a}-{b}'
        target=out/(key+'.json')
        if target.exists():
            old=read(target)
            check(old['sha256']==sha(out/old['name']),'previous render')
            clips.append(old);continue
        tracks=[track(i,a,'both' if pair else 'period'),track(i,b,'period')]
        left,right=[v['row']for v in tracks]
        check(all(left[q]==right[q]for q in ('speed','route','input_sha','length','x0')),'same route')
        check(np.array_equal(tracks[0]['ref'],tracks[1]['ref']),'same commands')
        panel={'t1w':'T1 wet proxy','t4w':'T4 wet proxy','t1d':'Dry / wet proxy','plain':'Hard surface'}
        title=f'{i}    /    '+panel[a]+f'    /    target {left["speed"]:.1f} m/s'
        labels=(['A    Swing 152 ms    /    overlap 24 ms','B    Swing 200 ms    /    overlap 50 ms']
                if pair else ['A    Dry proxy    /    friction 0.95','B    Wet proxy    /    friction 0.15'])
        x0,length=(left['x0'],left['length']) if a!='plain' else (1000.,1.)
        v=draw_pair(out,key,title,tracks,labels,x0,length,seconds=8.)
        if a=='plain':v.update(x0=None,width=None)
        put(target,v);clips.append(v)
        print(now(),key,v['sha256'],flush=True)
    put(out/'walk-evidence.json',dict(source=revision(),at=now(),clips=clips,simulation_only=True,
        selection='Retrospective demonstration: same 16277 start with opposite strict differences, upper middle ranked dry/wet slip difference in 0.9 m/s period, first 0.5 m/s straight plain.',
        timing='Real-time playback at 25 fps of stored 100 Hz MuJoCo states. 100 ms trailing world-x velocity. Slip and release checks at 500 Hz. Blue illustrates x-extent only. Darkened views are held terminal states.'))


if __name__=='__main__':main()
