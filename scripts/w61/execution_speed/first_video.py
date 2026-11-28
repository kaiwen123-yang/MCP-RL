"""Sample GPU engines while the existing official off-slot renderer encodes its first selected movie."""
import json,os,subprocess,time
from pathlib import Path
from column_build import ROOT,W
from register import E,read,save
QUEUE=ROOT/'work/w61/learning/W61-E-M1-hybrid-v1/e61-hybrid-m1-01/render-queue'
def workers(pid):
    for p in (Path('/proc')/str(pid)/'task').glob('*/children'):
        try:children=p.read_text().split()
        except FileNotFoundError:continue
        for c in children:
            proc=Path('/proc')/c
            try:
                argv=(proc/'cmdline').read_bytes().split(b'\0')
                if b'h264_nvenc' in argv:yield int(c)
            except FileNotFoundError:continue
            yield from workers(c)
def run():
    samples=[];created=read(E/'media-selection.json')['registered_unix']
    while True:
        completed=[]
        for p in (QUEUE/'rendered').glob('*.json'):
            if p.stat().st_mtime<created:continue
            r=read(p)
            if r.get('video_encoder')=='h264_nvenc':completed.append((r['render_closed_unix'],p,r))
        if completed:
            _,p,r=min(completed);cut=[x for x in samples if r['render_started_unix']<=x['unix']<=r['render_closed_unix']]
            save(E/'first-offslot-video.json',dict(id=r['id'],canonical_receipt=str(p),lease=r['lease'],kind=r['kind'],
                physical_slots=r['physical_slots'],released_before_draw=r['render_started_unix']>=r['lease_released_observed_unix'],
                render_wall_s=r['render_wall_s'],physical_s=r['physical_simulation_s'],frames=r['pts']['frames'],
                bytes=r['bytes'],source_sha256=r['source_sha256'],video_sha256=r['video_sha256'],hardware_encoder=r['video_encoder'],
                real_gpu_samples=cut,utilization_scope='whole shared card while the identified official NVENC child was alive'))
            print('first official NVENC clip',r['id'],r['pts']['frames'],r['render_wall_s'],len(cut),flush=True);return
        owner=subprocess.check_output(['tmux','list-panes','-t','w61-e-media-render','-F','#{pane_pid}'],text=True).splitlines()
        active=[c for o in owner for c in workers(int(o))]
        if active:
            fields=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,utilization.encoder,utilization.decoder,memory.free,power.draw','--format=csv,noheader,nounits'],text=True).strip().split(',')
            samples.append(dict(unix=time.time(),encoder_pids=active,graphics_or_compute_percent=int(fields[0]),nvenc_percent=int(fields[1]),nvdec_percent=int(fields[2]),free_gpu_mib=int(fields[3]),board_watts=float(fields[4])))
            time.sleep(.45)
        else:time.sleep(.9)
if __name__=='__main__':run()
