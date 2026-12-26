"""Paired native Go2 trajectory review at 1x. Never extrapolate past a terminal."""
from pathlib import Path
import hashlib, json, os, sys, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import mujoco as mj
from .common import BASE,POOL,PUB,check,read,sha,put,now,ROOT,revision
from .m_speed import xml
O='403a4d47f15aef791e6f326e4f2a9ac5e8f7f40c'
OBASE=BASE/('MCP-RL-p04-'+O[:12])/'work/p04'
PALETTE=['#39c8b6','#e59048']
def case(root,which,scene=None,route=0,speed=None):
    r=read(root/'result.json')
    check(sha(root/'data.json')==r['digest'] and not r['blocked'] and r['source'][:12]==root.parents[2].name[-12:],"closed source")
    key=root.name
    receipt=read(PUB/'complete'/(key+'.json'))
    check(r['source']==receipt['source'],"signed identity")
    v=read(root/'data.json')
    row=next(x for x in v.get('arms',v.get('rows',[]))if x.get('variant',x['key'])==which and x['route']==route and (scene is None or x['terrain']==scene) and (speed is None or x['speed']==speed))
    p=root/(row['key']+'.npz')
    check(sha(p)==row['trajectory_sha256'],'trajectory')
    with np.load(p)as z:
        a,b,c,t,r=z['state'],z['checks'],z['patch'],int(z['stride']),z['ref']
        lifts=z['lifts']if 'lifts'in z else None
        check(hashlib.sha256(z['command'].tobytes()).hexdigest()==row['ctrl_hash'],'command')
    check(len(b)==row['ticks'] and t==5 and len(a)==(len(b)+4)//5 and len(a)<=len(r),'sample counts')
    slip=np.cumsum(b[:,5].astype(float))
    check(abs(slip[-1]-row['slip_m'])<1.e-5,'slip identity')
    return dict(state=a,lifts=lifts,extra=c,checks=b,ref=r,slip=slip,row=row,job=key,source=receipt['source'],
                asset=[u['id']for u in receipt['assets']])
def typ(s):return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',s)
def bold(s):return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',s)
def draw_pair(folder,name,title,track,labels,x0,width,seconds=7.2,review=None):
    check(np.array_equal(track[0]['state'][0],track[1]['state'][0]),"same paired entry")
    # The ground tint is a map overlay; floor geometry is not re-simulated for the camera.
    model=mj.MjModel.from_xml_path(str(xml));d=mj.MjData(model)
    clocks=all(x.get('lifts')is not None for x in track)
    W,H=1440,828
    w,h=702,424
    model.vis.global_.offwidth=w;model.vis.global_.offheight=h
    model.vis.quality.offsamples=2
    cam=mj.MjvCamera();mj.mjv_defaultCamera(cam)
    cam.azimuth=105;cam.elevation=-15;cam.distance=1.31
    base=Image.new('RGB',(W,H),'#101d26')
    dra=ImageDraw.Draw(base)
    hl=bold(21);normal=typ(17);tiny=typ(15);big=bold(28);num=bold(22)
    dra.text((15,12),title,font=hl,fill='#f1f5f0')
    dra.text((W-15,15),"MCP-RL   /   P14   ·   SIMULATION   /   1x",font=normal,fill='#b8c5c9',anchor='ra')
    dra.line((14,52,W-14,52),fill='#3c555e')
    for j,c in enumerate(track):
        x=12+j*714
        dra.text((x,66),labels[j],fill=PALETTE[j],font=hl)
        dra.text((x+2,543),'Along-route speed' if review else 'Body speed',font=normal,fill='#adc0cb')
        dra.text((x+230,543),'Cumulative foot slip',font=normal,fill='#adc0cb')
        dra.text((x+490,543),'Failed load checks' if clocks else 'Peak cell sink',font=normal,fill='#adc0cb')
        for i in range(4):
            dra.line((x+40,711-i*28,x+w-5,711-i*28),fill='#344955')
            dra.text((x+33,711-i*28),f'{i*.4:.1f}',anchor='rm',font=tiny,fill='#adc0cb')
        dra.text((x+41,720),'0 s',font=tiny,fill='#adc0cb')
        dra.text((x+w-5,720),f'{seconds:g} s',anchor='ra',font=tiny,fill='#adc0cb')
        dra.text((x+201,721),'Speed (m/s)     dashed = command',font=tiny,fill='#adc0cb')
    dra.line((14,754,W-14,754),fill='#3c555e')
    dra.text((14,768),('Failed checks = earlier liftoffs without verified physical support.    ·    Shown only after a lift is commanded.' if clocks else 'Blue tint = test strip (horizontal extent only)     ·     Slip sums the contact-point travel of all stance feet.'),font=normal,fill='#c3d4d9')
    if review:
        dra.rectangle((0,755,1439,827),fill='#101d26')
        dra.text((14,763),review,font=normal,fill='#f9ddaa')
        dra.text((14,794),'Blue = test strip. Gold = commit. White = first command difference. Speed uses a trailing 100 ms. Dark = stopped trajectory.',font=tiny,fill='#c2d4d9')
    else:
        dra.text((14,795),'A darkened final pose has no later samples. Robot state replay at 25 frames/s; physics step 0.2 ms.',font=tiny,fill='#adc0cb')
    video=folder/(name+'.mp4')
    proc=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-n','-f','rawvideo','-s',f'{W}x{H}',
        '-pix_fmt','rgb24','-r','25','-i','-','-an','-c:v','libx264','-crf','18','-preset','veryfast',
        '-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
    colors=['#f8faf4','#fffffa']
    def X(c,i):return 40+round((w-45)*i/(seconds*100))
    def Y(v):return int(round(711-70*min(max(-.03,float(v)),1.30)))
    curves=[[],[]]
    try:
        with mj.Renderer(model,height=h,width=w)as renderer:
            for frame in range(round(seconds*25)):
                im=base.copy();draw=ImageDraw.Draw(im);tick=frame*20
                for j,c in enumerate(track):
                    x=12+j*714;end=len(c['checks'])
                    terminal=tick>=end
                    si=min(tick//5,len(c['state'])-1)
                    ci=min(tick,end-1)
                    a=c['state'];u=c['ref'];v=np.mean(a[max(0,si-9):si+1,19])
                    if review:
                        sl=slice(max(0,si-9),si+1)
                        v=np.mean(a[sl,19]*np.cos(u[sl,1])+a[sl,20]*np.sin(u[sl,1]))
                    d.qpos[:]=a[si,:19];d.qvel[:]=a[si,19:];mj.mj_forward(model,d)
                    cam.lookat[:]=[d.qpos[0]+.045,d.qpos[1],.175]
                    renderer.update_scene(d,camera=cam)
                    scene=renderer.scene
                    geom=scene.geoms[scene.ngeom]
                    mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_BOX,np.array([width/2,1.15,.0005]),
                        np.array([x0+width/2,0,.0006]),np.eye(3).ravel(),np.array([.24,.64,.81,.36],dtype='f4'))
                    scene.ngeom+=1
                    img=Image.fromarray(renderer.render())
                    if terminal:img=Image.blend(img,Image.new('RGB',img.size,'#0e1923'),.77)
                    im.paste(img,(x,102))
                    if terminal:
                        stop={'physical_fall/nonfoot':'Fall or non-foot contact','joint_range':'Joint range exceeded','empty_input':'No feasible command'}.get(c['row']['stop'],'Trajectory ended')
                        draw.text((x+34,278),stop,font=big,fill='white')
                        draw.text((x+34,325),f'Last sample at {(end-1)*.002:.3f} s   /   replay held',font=hl,fill='#f8c282')
                    draw.text((x+w-5,67),f'{ci*.002:4.2f} s',anchor='ra',font=hl,fill='#aec6cb')
                    for off,text in [(2,f'{v:.3f} m/s'),(230,f'{c["slip"][ci]:.3f} m'),(490,str(int(((c["lifts"][:,0]<=ci)&(c["lifts"][:,7]==0)).sum())) if clocks else f'{c["extra"][ci,21]*1000:.1f} mm')]:
                        draw.text((x+off,567),text,font=num,fill=colors[j])
                    if not terminal:
                        curves[j].append((x+X(c,si),Y(v)))
                    if len(curves[j])>1:draw.line(curves[j],fill=PALETTE[j],width=3)
                    for k in range(0,len(u)-8,15):
                        draw.line((x+X(c,k),Y(u[k,0]),x+X(c,k+8),Y(u[k+8,0])),fill='#9daeb4',width=2)
                    if review:
                        for mark,col in [(c['row']['consumed'],'#ffd36a'),(c['first_difference'],'#ffffff')]:
                            if mark>=0 and mark<=tick:
                                xi=x+X(c,mark/5)
                                draw.line((xi,616,xi,708),fill=col,width=2)
                    draw.line((x+X(c,si),619,x+X(c,si),712),fill='#a4bbc4',width=1)
                proc.stdin.write(im.tobytes())
    finally:
        proc.stdin.close()
        check(proc.wait()==0,'encode failed')
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-of','json','-select_streams','v:0','-show_entries',
        'stream=nb_frames,duration,codec_name,width,height',str(video)]))['streams'][0]
    check(int(probe['nb_frames'])==round(seconds*25)and abs(float(probe['duration'])-seconds)<.001,'clip duration')
    return dict(name=video.name,frame=probe,sha256=sha(video),bytes=video.stat().st_size,x0=x0,width=width,
        tracks=[dict(job=c['job'],asset=c['asset'],source=c['source'],row=c['row'])for c in track])
def main():
    dest=ROOT/'work/p14_media';dest.mkdir(exist_ok=True)
    for key,b,h,x,y,l,r in [
        ('traction-05',1,'01    Friction and slip   /   Go2   /   start 16320   /   0.5 m/s','grip32','ice','A     Friction 0.32','B     Friction 0.055'),
        ('traction-09',2,'02    Loss of traction   /   Go2   /   start 16320   /   0.9 m/s','grip32','slick','A     Friction 0.32','B     Friction 0.11'),
        ('support-09',2,'03    Yielding support   /   Go2   /   start 16320   /   0.9 m/s','firm','mild','A     Yield onset 85 N  /  depth limit 6 mm','B     Yield onset 65 N  /  depth limit 12 mm')]:
        root=OBASE/f'P04-dev-PX14O-control-surface-16320-{b}'
        report=dest/(key+'.json')
        if report.exists():
            check(sha(dest/(key+'.mp4'))==read(report)['sha256'],'existing output')
            continue
        tracks=[case(root,g)for g in (x,y)]
        v=draw_pair(dest,key,h,tracks,[l,r],.68+1.9*tracks[0]['row']['speed']-.018,1.10)
        put(report,v);print(now(),v['name'],v['bytes'],flush=True)
    put(dest/'evidence.json',dict(render_source=revision(),simulation_only=True,at=now(),frames='25 Hz from 100 Hz state; no interpolation. 100 ms trailing forward average. 500 Hz cumulative foot slip.',
       clips=[read(dest/(k+'.json')) for k in ('traction-05','traction-09','support-09')]))
if __name__=='__main__':main()
