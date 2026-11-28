"""Run each full encoder and renderer in a fresh process with the same playback state."""
import json,sys,subprocess,time,os,ctypes
from pathlib import Path
from media_bench import ROOT,WORK,RUN,E,media,quality,read

def one(kind,arm,tag):
    name='w61-e-final-ppo-s6001-v000-a-e30-nominal'
    item=(dict(id=name,kind='native',raw=str(RUN/'final-originals'/name),physical_result=str(E/'final-evaluation/ppo-s6001'/(name+'.json'))) if kind=='native'
        else read(RUN/'render-queue/items/e61-hybrid-m1-01-ppo-s6001-evaluate-v016-A-e000.json'))
    dest=WORK/'video-isolated'/kind/tag;dest.mkdir(parents=True,exist_ok=True)
    cap=media.Measurement()
    # Reset the display-only procedural texture RNG in this dedicated process.
    # No robot or learning process takes part in the replay.
    ctypes.CDLL(None).srand(1)
    pace=media.base.Pace() if arm=='old' else media.AdaptivePace()
    start=time.monotonic();movie,marker,probe,pts=media.encode(item,dest,pace,int(os.environ.get('W61_BENCH_CQ','12')) if arm=='nvenc' else False,cap)
    wall=time.monotonic()-start;w,h=(1280,720) if kind=='native' else (640,360)
    obj=dict(arm=arm,kind=kind,source=str(Path(item['raw'])/'trajectory.npz'),id=item['id'],render_wall_s=wall,
        rendered_frames=cap.frames,source_rgb_sha256=cap.hash.hexdigest(),pts=pts,probe=probe,
        representative_source_hashes={i:__import__('hashlib').sha256(v).hexdigest() for i,v in cap.sample.items()},
        rgb_psnr_db=quality(movie,cap,w,h),sampled_quality_frames=len(cap.sample),output_bytes=movie.stat().st_size,
        movie=str(movie),physical_slots=[],pacing=pace.facts())
    (dest/'measurement.json').write_text(json.dumps(obj,indent=2)+'\n')
    print(kind,arm,round(wall,2),cap.frames,obj['source_rgb_sha256'][:12],flush=True)
def main():
    for kind,arms in (('curve',('nvenc','old','adaptive')),('native',('old','nvenc','adaptive'))):
        for arm in arms:
            dest=WORK/'video-isolated'/kind/arm
            if (dest/'measurement.json').exists():continue
            subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),kind,arm,arm],check=True)
    rates=read(RUN/'parallel-final/eta-live.json')['median_historical_active_upload_MiB_s']*2**20
    study={}
    for kind in ('curve','native'):
        g={arm:read(WORK/'video-isolated'/kind/arm/'measurement.json') for arm in ('old','nvenc','adaptive')}
        ref=g['old']
        def total(a):return a['render_wall_s']+a['output_bytes']/rates
        for k,a in g.items():
            a['same_all_input_frames']=a['source_rgb_sha256']==ref['source_rgb_sha256']
            a['same_complete_clock']=(a['pts']['sha256']==ref['pts']['sha256'] and a['rendered_frames']==ref['rendered_frames'])
            a['speed']=ref['render_wall_s']/a['render_wall_s'];a['render_and_upload_speed']=total(ref)/total(a)
            a['qualified']=(a['same_all_input_frames'] and a['same_complete_clock'] and a['rgb_psnr_db']>=ref['rgb_psnr_db']-.02 and a['render_and_upload_speed']>1.025)
        selected=min((k for k in g if g[k]['qualified']),key=lambda k:total(g[k]),default='old')
        study[kind]=dict(selected=selected,arms=g,upload_bytes_s=rates)
    (WORK/'video-isolated.json').write_text(json.dumps(study,indent=2)+'\n')
    print('Selected',{k:v['selected'] for k,v in study.items()},flush=True)
if __name__=='__main__':
    if len(sys.argv)==4:one(*sys.argv[1:])
    else:main()
