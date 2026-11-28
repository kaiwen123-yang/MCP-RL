"""Compare the full W61 nominal and policy-curve videos out of the physical pool."""
import json,math,sys,time,subprocess
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'scripts/w61/learning'),str(ROOT/'scripts/w61'),str(ROOT/'scripts')]
import media
WORK=ROOT/'work/w61/learning/execution-speed-v2'
E=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/learning/e61-hybrid-m1-01'
RUN=ROOT/'work/w61/learning/W61-E-M1-hybrid-v1/e61-hybrid-m1-01'
read=lambda p:json.loads(p.read_bytes())
def quality(movie,cap,width,height):
    size=width*height*3;total=0.;n=0
    cmd=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-threads','1','-filter_threads','1','-i',str(movie),'-f','rawvideo','-pix_fmt','rgb24','-']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as dec:
        for i in range(cap.frames):
            data=dec.stdout.read(size)
            if len(data)!=size:raise ValueError('Truncated decoded frame')
            if i in cap.sample:
                a=np.frombuffer(cap.sample[i],'u1').astype('f4');b=np.frombuffer(data,'u1').astype('f4')
                diff=a-b;total+=float(np.sum(diff*diff,dtype=np.float64));n+=diff.size
        if dec.stdout.read(1) or dec.wait():raise ValueError('Encoded frame count differs')
    return 10*math.log10(255**2/(total/n))

def compare(kind,item,order):
    stage={};captures={}
    for arm in order:
        dest=WORK/'video'/kind/arm;dest.mkdir(parents=True,exist_ok=True)
        cap=media.Measurement()
        pace=media.base.Pace() if arm=='old' else media.AdaptivePace()
        begin=time.monotonic()
        movie,marker,probe,pts=media.encode(item,dest,pace,arm=='nvenc',cap)
        wall=time.monotonic()-begin
        w,h=(1280,720) if kind=='native' else (640,360)
        stage[arm]=dict(movie=str(movie),render_wall_s=wall,bytes=movie.stat().st_size,
                        raw_rgb_sha256=cap.hash.hexdigest(),frame_count=cap.frames,probe=probe,pts=pts,
                        pace=pace.facts(),sampled_rgb_psnr_db=quality(movie,cap,w,h),quality_frames=len(cap.sample))
        print(kind,arm,round(wall,2),cap.frames,stage[arm]['sampled_rgb_psnr_db'],flush=True)
    ref=stage['old']
    measured=read(RUN/'parallel-final/eta-live.json')['median_historical_active_upload_MiB_s']*2**20
    def total(arm):return stage[arm]['render_wall_s']+stage[arm]['bytes']/measured
    for name,row in stage.items():
        row['identical_source_rgb_and_clock']=(row['raw_rgb_sha256']==ref['raw_rgb_sha256'] and row['pts']['sha256']==ref['pts']['sha256'] and row['frame_count']==ref['frame_count'])
        row['wall_ratio_vs_old']=ref['render_wall_s']/row['render_wall_s']
        row['render_and_upload_ratio_vs_old']=total('old')/total(name)
        row['qualified']=row['identical_source_rgb_and_clock'] and row['sampled_rgb_psnr_db']>=ref['sampled_rgb_psnr_db']-.02 and row['render_and_upload_ratio_vs_old']>1.025
    selected=min((k for k in stage if stage[k]['qualified']),key=total,default='old')
    return dict(arms=stage,selected=selected,id=item['id'],source=str(Path(item['raw'])/'trajectory.npz'),physical_slots=0,upload_bytes_s=measured)
def run():
    name='w61-e-final-ppo-s6001-v000-a-e30-nominal'
    jobs={'native':dict(id=name,kind='native',raw=str(RUN/'final-originals'/name),physical_result=str(E/'final-evaluation/ppo-s6001'/(name+'.json'))),
          'curve':read(RUN/'render-queue/items/e61-hybrid-m1-01-ppo-s6001-evaluate-v016-A-e000.json')}
    out={}
    for kind,order in [('native',('old','nvenc','adaptive')),('curve',('nvenc','adaptive','old'))]:
        out[kind]=compare(kind,jobs[kind],order)
        (WORK/'video-comparison.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
