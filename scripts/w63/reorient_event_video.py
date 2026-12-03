"""Align a fixed sample of four existing P2 movies with recorded native events and route endpoints."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

from w63.fr_epoch_evidence import replay
from w63.schedule import WORK

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'results/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w63/development/source-stance/evidence-26fa0cd984d763d2.json'
NATIVE=('native_registration_s','old_low_release_s','flight_confirmation_available_s','new_RR_onset_s','first_interference_s')

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def selected_frames(movie,ids):
    width,height=320,120
    ids=sorted(set(ids))
    filt='select='+ '+'.join('eq(n\\,'+str(i)+')' for i in ids)+f',scale={width}:{height}'
    raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-threads','1','-i',str(movie),
            '-filter_threads','1','-vf',filt,'-vsync','0','-pix_fmt','rgb24','-threads','1','-f','rawvideo','pipe:1'])
    stride=width*height*3
    if len(raw)!=stride*len(ids):raise ValueError('Frame count disagrees with ffprobe PTS index')
    return {ix:Image.frombytes('RGB',(width,height),raw[k*stride:(k+1)*stride]) for k,ix in enumerate(ids)}

def main(output):
    output.mkdir(parents=True,exist_ok=True)
    prior=read(SOURCE)['native_rows'];rows=[]
    for case in 'AB':
        sheet=Image.new('RGB',(320*6,148*2),(27,31,34));draw=ImageDraw.Draw(sheet)
        job=f'p2-ac-m630801-s63091-{case}';parent=WORK/'jobs'/job
        registration=read(parent/'support/registration.json')
        vids=read(WORK/'jobs'/('video-'+job)/'receipt.json')['movies']
        for y,arm in enumerate(('A0C0','A0C1')):
            orig=parent/arm/'result.json';r=read(orig);check=replay(orig.parent,r,registration)
            before=prior.get(job,{}).get(arm)
            comparison={k:(before[k]==check[k]) for k in NATIVE} if before else None
            if comparison and not all(comparison.values()):raise ValueError((job,arm,comparison))
            movie=next(m for m in vids if Path(m['source_receipt']).parent.name==arm)
            if movie['sha256']!=sha(movie['path']) or movie['source_sha256']!=sha(orig):raise ValueError('Movie/source identity mismatch')
            with np.load(movie['pts_file']) as z:physics=z['physical_s'];pts=z['ffprobe_pts_s']
            confirmed=next((e['t'] for e in check['events'] if e['event']=='sustained_reload'),None)
            # The trace label is retained when two native events land in a single video frame.
            events=[('registered',check['native_registration_s']),('first-low',check['old_low_release_s']),
                    ('flight-confirm',check['flight_confirmation_available_s']),('RR-confirm',confirmed),
                    ('turn-reference',r['query_start_s']+11.),('endpoint',r['query_end_s'])]
            mapped=[]
            for kind,stamp in events:
                if stamp is None:mapped.append(dict(event=kind,observed=False));continue
                k=min(len(physics)-1,int(np.searchsorted(physics,stamp-1e-7)))
                mapped.append(dict(event=kind,observed=True,native_s=stamp,frame=k,recorded_pose_s=float(physics[k]),pts_s=float(pts[k])))
            frames=selected_frames(movie['path'],[e['frame'] for e in mapped if e['observed']])
            for x,e in enumerate(mapped):
                if e['observed']:sheet.paste(frames[e['frame']],(320*x,148*y))
                label=f"{case}/{arm} {e['event']} "+(f"PTS {e['pts_s']:.3f}s" if e['observed'] else 'unobserved')
                draw.text((320*x+4,148*y+121),label,fill='white')
            rows.append(dict(job=job,arm=arm,source_sha256=sha(orig),movie_sha256=movie['sha256'],
                             native_samples=check['native_samples'],matched_reference=comparison,source_clock={k:check[k] for k in NATIVE},
                             native_RR_confirmation=confirmed,route_completed=r['route_returned'],home_error_m=r['home_error_m'],
                             old_mechanism=r['mechanism'],event_frames=mapped))
        sheet.save(output/f'native-events-{case}.jpg',quality=88)
    (output/'native-video-events.json').write_text(json.dumps(dict(selection='first preregistered development material and seed, both cases, fixed CPU and MPPI A0',source_sha256=sha(SOURCE),rows=rows,
        robot_steps=0,training_used=0,scope='Historical P2 recordings and native replay; this does not qualify a new controller.'),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main(Path(sys.argv[1]))
