"""U5 training illustrations. The registered paths are read; no action is recomputed."""
from .common import *
from . import u5_early as a
from .evidence_video import draw_pair
import numpy as np

CASES=[
 ('01-guard',14928,1,'p0_k0','p0_k4','Program selection vs actual release',
   ['A    Protected nominal','B    Extra overlap'],
   'Same natural contact. The screen keeps B but removes A. A passes and B ends on right front calf contact.'),
 ('02-rigid',14928,1,'p0_k3','p7_k3','Low traction  /  rigid',
   ['A    Natural  +  compact internal','B    Test  +  compact internal'],
   'Same continuation. A ends on right front calf contact. B completes and passes. The nominal program also passes.'),
 ('03-yield',14928,3,'p0_k3','p7_k3','Low traction  /  yielding',
   ['A    Natural  +  compact internal','B    Test  +  compact internal'],
   'The same contrast reverses. Both finish. B misses the 0.090 m/s tracking bound, with RMSE 0.0919 m/s.'),
 ('04-load',14928,1,'p0_k0','p0_k1','A fast transfer can miss load support',
   ['A    Original allocation','B    Internal redistribution'],
   'B tracks speed more closely but misses the load criterion at 4.446 s. The 25 fps image cannot verify a 2 ms event.'),
 ('05-braking',14929,1,'p0_k0','p7_k3','Lower speed  /  brake and recover',
   ['A    Protected nominal','B    Test  +  compact internal'],
   'Both complete. This start passes under all 72 assigned programs and surfaces. No binary gain is possible here.'),
]


def comparison(i,h,first,second):
    doc=a.prior(i)
    tracks=[a.original(doc,h,key)for key in [first,second]]
    r,s=[t['row']for t in tracks]
    check(all(r[name]==s[name]for name in ['input_sha','event','speed','x0','length','profile','field']),'condition')
    x,y=tracks
    q=min(len(x['command']),len(y['command']))
    diff=np.flatnonzero(np.any(x['command'][:q]!=y['command'][:q],axis=1))
    check(len(diff)>0 and diff[0]>=r['event'],'same pre-signal command')
    check(np.array_equal(x['ref'][:q//5],y['ref'][:q//5]),'same motion request')
    check(np.array_equal(x['state'][:diff[0]//5],y['state'][:diff[0]//5]),'same states before change')
    for t in tracks:t['first_difference']=int(diff[0])
    return tracks,r['x0'],r['length']


def main():
    dst=ROOT/'work/u5_media';dst.mkdir(exist_ok=True)
    result=[]
    for name,i,h,u,v,description,labels,text in CASES:
        key='u5-'+name
        note=dst/(key+'.json')
        if note.exists():
            proof=read(note)
            check(sha(dst/proof['name'])==proof['sha256'],'archive')
            result.append(proof);continue
        tracks,start,width=comparison(i,h,u,v)
        out=draw_pair(dst,key,f'{i}    /    {description}',tracks,labels,start,width,seconds=7.2,review=text)
        out.update(parent=i,field=h,programs=[u,v],first_difference=tracks[0]['first_difference'],
                   case_note=text,event=tracks[0]['row']['event'])
        put(note,out);result.append(out)
        print(now(),name,out['sha256'],flush=True)
    put(dst/'u5-video-evidence.json',dict(renderer=revision(),source=a.REV,at=now(),clips=result,
        purpose='Outcome-aware training counterexamples and a lower-speed negative control. No policy-level estimation.',
        timing='25 frames/s. 100 Hz states and reference. Speed is the trailing 100 ms component along the request. '
        'Motion, command and load checks are 500 Hz. The gold mark is the legal decision, white is the first '
        'difference in applied commands. Dark images hold the final saved pose. Blue denotes strip extent only.',
        raw='See job and content digests for each original trajectory. Simulation only. The U5 delivery panel is separate.'))


if __name__=='__main__':main()
