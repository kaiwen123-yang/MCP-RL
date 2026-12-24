"""Simulation trajectory review. No re-simulation or pose interpolation."""
from p14.m_speed import *
from p14 import j,k
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import sys,subprocess
def show(source,out,preview=False):
    # The first official matched start and the first independent 60 s run are fixed.
    folder=source/'work/p04'
    def series(p):
        check(sha(p/'rollout.npz')==read(p/'result.json')['digest'],'trace integrity')
        with np.load(p/'rollout.npz')as z:return z['state'],z['ref']
    prior=j.KW/(k.PREFIX+'control-03-15800-2-0')/'run-cadence'
    old=np.load(prior/'motion.npz')['physical'][:,1:38]
    paired,r0=series(folder/'P04-dev-PX14M-control-replay-15800/run-v2t0')
    check(np.array_equal(old[0],paired[0]),'moving start')
    tests=[('matched-09',[(old,'K   /   CADENCE', '#ffae74'),(paired,'M   /   LOAD-SYNC','#53e5bd')],r0,12)]
    if not preview:
        full,r=series(folder/'P04-dev-PX14M-control-fresh-16320/run-long3')
        tests.append(('continuous-12',[(full,'M   /   60 s   /   RUN 16320','#53e5bd')],r,60))
    m=mj.MjModel.from_xml_path(str(xml));d=mj.MjData(m)
    m.vis.global_.offwidth=1280;m.vis.global_.offheight=720
    m.vis.quality.offsamples=2
    def font(n):return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',n)
    head,small,large=font(19),font(16),font(23)
    cam=mj.MjvCamera();mj.mjv_defaultCamera(cam)
    cam.azimuth=110;cam.elevation=-17
    for key,tracks,ref,sec in tests:
        wid=640 if len(tracks)>1 else 960;hi=396 if len(tracks)>1 else 540
        W,H=wid*len(tracks),hi+108
        cam.distance=1.34 if len(tracks)==2 else 1.62
        if not preview:
            enc=subprocess.Popen(['ffmpeg','-loglevel','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','25','-i','-','-an','-codec:v','libx264','-preset','veryfast','-crf','18','-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(out/(key+'.mp4'))],stdin=subprocess.PIPE)
        with mj.Renderer(m,height=hi,width=wid) as renderer:
            for tick in ([1420] if preview else range(0,500*sec,20)):
                img=Image.new('RGB',(W,H),'#101b2c');draw=ImageDraw.Draw(img)
                for a,(data,caption,color)in enumerate(tracks):
                    x=a*wid
                    n=min(tick,len(data)-1)
                    d.qpos[:]=data[n,:19];d.qvel[:]=data[n,19:];mj.mj_forward(m,d)
                    cam.lookat[:]=[d.qpos[0]+.06,d.qpos[1],.19]
                    renderer.update_scene(d,camera=cam)
                    frame=Image.fromarray(renderer.render())
                    if tick>=len(data):
                        frame=Image.blend(frame,Image.new('RGB',frame.size,'#101b2c'),.75)
                    img.paste(frame,(x,48))
                    draw.text((x+18,12),caption,fill=color,font=head)
                    draw.text((x+wid-195,13),'GO2  /  SIMULATION',font=small,fill='#9baabe')
                    z=data[max(0,n-49):n+1]
                    v=np.mean(z[:,19]*np.cos(ref[max(0,n-49):n+1,1])+z[:,20]*np.sin(ref[max(0,n-49):n+1,1]))
                    if tick>=len(data):
                        draw.text((x+40,hi//2+10),f'ENDED AT {len(data)*.002:.3f} s',font=large,fill=color)
                        draw.text((x+40,hi//2+47),'Fall / non-foot contact   |   final pose held',font=small,fill='white')
                        line='No further samples'
                    else:
                        line=f'{tick*.002:5.2f} s     Cmd {ref[tick,0]:.2f}     Speed {v:.2f} m/s      Height {d.qpos[2]:.3f} m'
                    draw.text((x+17,hi+63),line,fill='#edf4fe',font=small)
                    draw.rectangle((x,hi+102,x+int(wid*tick/(sec*500)),hi+107),fill=color)
                if preview:img.resize((960,378)).save(out/'check.jpg')
                else:enc.stdin.write(img.tobytes())
        if not preview:
            enc.stdin.close();check(enc.wait()==0,'encode');print(key,sha(out/(key+'.mp4')),flush=True)

if __name__=='__main__':
    check(os.environ.get('W61_SLOTS'),'GPU lease')
    show(Path(sys.argv[1]),Path(sys.argv[2]),len(sys.argv)>3)
