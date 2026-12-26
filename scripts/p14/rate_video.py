"""The same controller and strong failure controls under two numerical contact conventions."""
from .evidence_video import *
from . import j2,c2,v2
V2='a5909eacdfd0a2d9bc05b62707a76e04c572bc08'
SRC=BASE/('MCP-RL-p04-'+V2[:12])/'work/p04'
def match(i,h):
    p=c2.JW/j2.job(i);q=SRC/v2.job(i)
    d=read(p/'data.json')
    route=d['spec']['route'];world=['sham','slick','yield','both'][h]
    a=case(p,f'h{h}a0b0c0',scene=world,route=route,speed=.9)
    b=case(q,'coupled',scene=world,route=route,speed=.9)
    check(not b['row']['forced']and a['row']['ctrl_hash']!=b['row']['ctrl_hash'],'unique closed loop')
    check(a['row']['trajectory_sha256']==b['row']['original_hash']and a['source']==c2.CFG['J2']and b['source']==V2,'matched original')
    with np.load(p/(a['row']['key']+'.npz'))as u,np.load(q/(b['row']['key']+'.npz'))as v:
        x,y=u['command'],v['command'];n=min(len(x),len(y))
        first=int(np.flatnonzero(np.any(x[:n]!=y[:n],axis=1))[0])
    check(first>=a['row']['patch_tick'],'change before exposure')
    a['first_difference']=first;b['first_difference']=first
    return [a,b],d['x0'],d['spec']['width'],first
def main():
    dest=ROOT/'work/rate_media';dest.mkdir(exist_ok=True)
    clips=[]
    for name,title,i,h,review in [
        ('material-16200','01    Same controller   /   different load transfer',16200,2,'One-way sink, onset 70.19 N. First 120 ms after the original trigger: 48 vs 0 target-foot readings below 1 N.'),
        ('stopped-16204','02    Counterexample   /   neither controller run completes',16204,2,'Both reach a joint boundary. A less intermittent load cannot by itself guarantee continued support.'),
        ('timing-16205','03    Counterexample   /   motion regained, one bad release',16205,3,'Right: the robot reaches the end, but one liftoff fails the same three-sample load test. Both fail strict scoring.')]:
        entry=dest/(name+'.json')
        if entry.is_file():
            rec=read(entry);check(sha(dest/(name+'.mp4'))==rec['sha256'],'existing film')
            clips.append(rec);continue
        rows,x0,width,t=match(i,h)
        caption=['A    Geometry update only','B    Coupled rate and force']
        meta=draw_pair(dest,name,title,rows,caption,x0,width,seconds=6.,review=review)
        meta.update(first_changed_target=t,note=review)
        put(entry,meta);clips.append(meta);print(name,meta['bytes'],flush=True)
    put(dest/'rate-evidence.json',dict(source=revision(),at=now(),simulation_only=True,clips=clips,
         selection='First diagnostic case, remaining joint failure, and first mixed-ground case that finishes but fails load scoring. No physics or command extrapolation.'))
if __name__=='__main__':main()
