"""Exercise the selected production media entry point on already released real E leases."""
import fcntl,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'scripts/w61/learning'),str(ROOT/'scripts/w61'),str(ROOT/'scripts')]
import evaluation_media as live
from media_bench import RUN,E,WORK
from register import save
def main():
    name='w61-e-final-ppo-s6001-v000-a-e30-nominal';p=E/'final-evaluation/ppo-s6001'
    curve=json.loads((RUN/'render-queue/items/e61-hybrid-m1-01-ppo-s6001-evaluate-v016-A-e000.json').read_bytes())
    native=dict(id=name,kind='native',lease=name,raw=str(RUN/'final-originals'/name),physical_receipt=str(p/(name+'-summary.json')),physical_result=str(p/(name+'.json')),actor_sha256=json.loads((p/(name+'-summary.json')).read_bytes())['actor_sha256'])
    rows=[]
    for item in (curve,native):
        with (live.QUEUE/'render.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if any(not (live.DONE/p.name).exists() for p in live.INTENTS.glob('*.json')):raise RuntimeError('A waiting original movie takes precedence over the proof')
            rec=live.render_one(item,proof=True,verify_selected=True)
        if not rec or rec['video_encoder']!='h264_nvenc' or not rec['same_frame_count_and_pts']:raise ValueError('Production media verification failed')
        rows.append(rec)
        print(item['kind'],rec['render_wall_s'],rec['video_encoder'],rec['same_frame_count_and_pts'],flush=True)
    dest=E.parent/'w61-e-execution-speed-v2/production-media-proof.json'
    save(dest,dict(physical_runs_launched=0,physical_slots=0,published_originals_preserved=True,evidence=rows))
if __name__=='__main__':main()
