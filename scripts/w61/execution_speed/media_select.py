"""Select the smallest full-quality NVENC candidate after timing its entire original renderer."""
import json,os,sys,time,subprocess,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];WORK=ROOT/'work/w61/learning/execution-speed-v2'
E=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w61/learning/w61-e-execution-speed-v2'
def read(p):return json.loads(p.read_bytes())
def save(path,d):
    path.parent.mkdir(parents=True,exist_ok=True);q=path.with_name(path.name+'.pending')
    q.write_text(json.dumps(d,indent=2)+'\n');q.replace(path)
def run():
    retained=E/'media-selection.json'
    if retained.is_file():
        original=read(retained)
        if original['source_sha256']!=hashlib.sha256((HERE/'media.py').read_bytes()).hexdigest():
            raise ValueError('Published renderer and selected source differ')
        print('Existing measured hardware selection',[(k,v['selected']) for k,v in original['kinds'].items()],flush=True)
        return
    while True:
        p=WORK/'video-cq-results.json'
        if p.is_file() and set(read(p))=={'curve','native'}:break
        time.sleep(4)
    tested=read(p);isolated=read(WORK/'video-isolated.json');all_cases={}
    for kind,r in tested.items():
        options=dict(r['alternatives'])
        options['12']=dict(cq=12,passed=r['fidelity_passed'],quality=r['nvenc'],bytes=Path(r['gpu_movie']).stat().st_size)
        supported=[v for v in options.values() if v['passed']]
        if not supported:all_cases[kind]=dict(selected='original',reason='Full fidelity comparison');continue
        chosen=min(supported,key=lambda q:q['bytes']);cq=chosen['cq']
        tag=f'chosen-cq{cq}';final=WORK/'video-isolated'/kind/tag/'measurement.json'
        if not final.exists():
            subprocess.run([sys.executable,'-u',str(HERE/'isolated_media.py'),kind,'nvenc',tag],check=True,env=dict(os.environ,W61_BENCH_CQ=str(cq)))
        old=isolated[kind]['arms']['old'];new=read(final);rate=isolated[kind]['upload_bytes_s']
        time_ratio=old['render_wall_s']/new['render_wall_s']
        total_ratio=(old['render_wall_s']+old['output_bytes']/rate)/(new['render_wall_s']+new['output_bytes']/rate)
        equal=r['both_encoded_from_same_buffer'] and r['all_frame_clocks_match'] and new['pts']['sha256']==old['pts']['sha256'] and new['rendered_frames']==r['whole_frames']
        good=equal and time_ratio>1.025 and total_ratio>1.025
        all_cases[kind]=dict(selected='h264_nvenc' if good else 'original',cq=cq,full_frames=r['whole_frames'],
          measured_old_s=old['render_wall_s'],measured_new_s=new['render_wall_s'],speed=time_ratio,render_and_upload_speed=total_ratio,
          physical_duration_s=float(new['probe']['duration']),old_bytes=old['output_bytes'],new_bytes=new['output_bytes'],
          original_rgb_quality=r['old'],selected_rgb_quality=chosen['quality'],shared_all_pixels_and_pts=equal,
          source_trajectory_sha256=r['source_sha256'],same_input_raw_sha256=r['raw_rgb_sha256'],pts_sha256=r['new_pts']['sha256'])
    save(E/'media-selection.json',dict(kinds=all_cases,renderer='EGL original geometric cameras/overlays with resource-adaptive pacing; NVENC p4 VBR',
        source_sha256=hashlib.sha256((HERE/'media.py').read_bytes()).hexdigest(),draw_source='Independent original renderer passes have small raster differences. Encoder fidelity measured by feeding both paths each exact raw RGB frame and scoring every decoded pixel against its common lossless reference.',
        registered_unix=time.time(),physical_slots=0))
    for k,v in all_cases.items():print(k,v,flush=True)
if __name__=='__main__':run()
