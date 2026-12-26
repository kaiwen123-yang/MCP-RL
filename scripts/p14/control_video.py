"""Preselected Y/S2 paired successes and one regression, rendered only after publication."""
from .evidence_video import *
from . import y,s2
def main():
    dest=ROOT/'work/control_media';dest.mkdir(exist_ok=True)
    revY='f449c9b7717ea0d599f398091630f50892e5fbf7'
    revS='efaa1300585ab94344a4db3183c7c2f9b31a7c94'
    clips=[]
    for key,title,i,medium in [
       ('grip-16360','01    Traction   /   friction 0.11',16360,'slick'),
       ('yield-16360','02    Yield onset 65 N   /   limit 12 mm',16360,'mild'),
       ('failure-16365','03    Regression   /   friction 0.055',16365,'ice'),
       ('support-16376','04    Estimated support   /   hard floor',16376,'hard')]:
        status=dest/(key+'.json')
        if status.exists():
            rec=read(status)
            check(sha(dest/(key+'.mp4'))==rec['sha256'],'completed clip')
            clips.append(rec);continue
        hard=medium=='hard'
        h=revS if hard else revY
        job=s2.job('check',i,0)if hard else y.job(i,0)
        path=BASE/('MCP-RL-p04-'+h[:12])/'work/p04'/job
        tracks=[case(path,m,scene=medium,speed=.9)for m in (['prior','strong'] if hard else ['M','Y5'])]
        if hard:
            # The source has multiple hard-floor speeds. Select exactly 0.9 m/s.
            for c in tracks:check(c['row']['unverified_lifts']==int((c['lifts'][:,7]==0).sum()),'lift record')
        for c in tracks:check(c['row']['speed']==.9 and c['source']==h,'signed arm')
        labels=['A     Prior interval force','B     Current IMU correction + margin'] if hard else ['A     M   /   original control','B     Y5   /   reach and traction feedback']
        x0=1000. if hard else .68+1.9*.9+(.018 if (i//2)%2 else -.018)
        c=draw_pair(dest,key,title+f'   /   start {i}   /   0.9 m/s',tracks,labels,x0,1.1,12. if hard else 7.2)
        if hard:c.update(x0=None,width=None)
        put(status,c);clips.append(c);print(now(),key,c['bytes'],flush=True)
    put(dest/'control-evidence.json',dict(source=revision(),at=now(),simulation_only=True,clips=clips,
                selection="Matched first confirmation parent for two gains, the one Y5 regression, first hard sensor confirmation. No interpolation. No resimulation."))
if __name__=='__main__':main()
