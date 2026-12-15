"""Create original-speed paired P07 trajectory reviews on the PC.

Set PYTHONPATH so Python can load numpy, Pillow, opencv-python, numba, mujoco
3.2.3 and imageio-ffmpeg. Use the original G1-project-go2.xml and its assets/.
1. python -B scripts/p07review/replay_extract.py <scratch>
2. python -B scripts/p07review/replay_frames.py <scratch> <folder_with_xml>
3. python -B scripts/p07review/replay_render.py <scratch>
No simulation or controller calls. The camera tracks XY with a fixed orientation
per pair. Forces and measured velocities use the logged channels exclusively.
"""
from pathlib import Path
from functools import lru_cache
import sys, os, json, hashlib, subprocess as sp, time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import cv2,imageio_ffmpeg
from replay_geometry import WIDTH,HEIGHT,XML_SHA
from replay_frames import YAW

W,H=1440,954
X=(30,734)
PANEL={'now':'立即反向转弯','straight':'放行后直行','lag30':'延后 600 ms 转弯'}
INK='#F2F6F9'; DIM='#A7BECF'; BG='#101D2B'; BOX='#192C3E'; LINE='#385165'
GOLD='#FFCF70'; RED='#FF9875'; GREEN='#62DEC1'; BLUE='#96C6FF'
@lru_cache(None)
def font(px,b=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',px)
def put(d,x,y,s,px=19,c=INK,b=False,align='lm'):
    d.text((x,y),str(s),fill=c,font=font(px,b),anchor=align)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def open_pair(folder,z,meta,i):
    result=[]
    for side in ['failure','reference']:
        key=f'{i}_{side}'
        source=meta[key];trace=z[key+'_trace'];command=z[key+'_command']
        assert np.isfinite(trace).all() and len(trace)==source['valid_samples']
        speed=np.linalg.norm(trace[:,19:21],axis=1)
        q=trace[:,3:7].astype(float)
        tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,1]**2+q[:,2]**2)/np.sum(q*q,axis=1),-1,1)))
        result.append(dict(folder=folder/key,s=source,r=trace,cmd=command,tilt=tilt,speed=speed))
    f,g=result
    assert f['s']['input_digest']==g['s']['input_digest'] and np.array_equal(f['cmd'],g['cmd'])
    assert not f['s']['strict'] and g['s']['strict']
    return result

def base(pair,i):
    a=pair[0]['s']; stop=a['stop']*.02; go=a['restart']*.02
    fall=a['kind']=='fall'
    pic=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(pic)
    put(d,30,33,f"P07    /    {i:02d}      "+("换支后的跌倒" if fall else "停稳窗口超速"),28,INK,True)
    put(d,465,35,f"场景 {a['world']}    ·    {PANEL[a['panel']]}    ·    同一起点与指令",20,DIM)
    d.line((30,78,1410,78),fill=LINE,width=5)
    for t,n,anchor in [(0.,'0 s','lm'),(stop,f'停令 {stop:.2f}','rm'),(go,f'{go:.2f} 放行','lm'),(12.,'12 s','rm')]:
        x=30+t/12*1380
        d.line((x,70,x,87),fill=GOLD,width=2)
        put(d,x+(-6 if t==stop else 6 if t==go else 0),97,n,16,GOLD if t in (stop,go) else DIM,False,anchor)
    d.line((30+115*stop,78,30+115*go,78),fill=GOLD,width=5)
    if fall:
        ft=a['valid_samples']/500
        d.line((30+115*ft,69,30+115*ft,87),fill=RED,width=3)
        put(d,30+115*ft,97,f"跌倒 {ft:.2f}",16,RED,False,'mm')
    for j,v in enumerate(pair):
        x=X[j];s=v['s'];color=(RED,GREEN)[j]
        d.rounded_rectangle((x-3,120,x+WIDTH+3,892),radius=14,fill=BOX)
        put(d,x+14,145,('跌倒例' if fall else '停稳失败例') if j==0 else '同指令通过例',23,color,True)
        put(d,x+WIDTH-14,145,f"coupled   /   训练种子 {s['seed']}",19,DIM,False,'rm')
        bx=x+58; by=729; bw=WIDTH-82; bh=117
        d.line((x+13,650,x+WIDTH-13,650),fill=LINE,width=1)
        if fall:
            put(d,x+14,675,'躯干倾角  /  °',20,INK,True)
            put(d,x+WIDTH-14,675,f"放行后首秒   {s['post_switch_count']} 次有序换支",18,color,False,'rm')
            put(d,x+14,706,f"首次换支  +{s['first_exchange_ms']} ms",16,DIM)
            label=(f"跌倒触发  +{s['valid_samples']/500-go:.2f} s" if j==0 else '完整运行 12.00 s')
            put(d,x+WIDTH-14,706,label,16,color,False,'rm')
            samples=v['tilt']; ymax=80.
            visual=np.arange(1,len(samples)+1)/6000
            ticks=[(0,'0'),(.25,'3'),(.5,'6'),(.75,'9'),(1,'12 s')]
            markers=[(stop/12,GOLD),(go/12,GOLD),((go+s['first_exchange_ms']/1000)/12,BLUE)]
            levels=(0,40,80)
        else:
            put(d,x+14,675,'停令末 200 ms  /  水平速度',19,INK,True)
            put(d,x+WIDTH-14,675,f"500 Hz 超限 {s['exceed_count_500']}/101    50 Hz 超限 {s['exceed_count_50']}/11",16,color,True,'rm')
            put(d,x+14,706,f"500 Hz 峰值  {s['speed_max_500']:.4f}     50 Hz 峰值  {s['speed_max_50']:.4f}    m/s",16,DIM)
            put(d,x+WIDTH-14,706,"阈值  0.0500",16,GOLD,False,'rm')
            b=s['restart']*10
            samples=v['speed'][b-101:b]; ymax=.08
            assert len(samples)==101
            visual=np.arange(101)/100
            ticks=[(0,'−200'),(.25,'−150'),(.5,'−100'),(.75,'−50'),(1,'0 ms')]
            markers=[];levels=(0,.025,.05,.08)
        px=lambda u:round(bx+u*bw)
        py=lambda y:round(by+bh-y/ymax*bh)
        for value in levels:
            col=GOLD if value==.05 else LINE
            d.line((bx,py(value),bx+bw,py(value)),fill=col,width=2 if value==.05 else 1)
            put(d,bx-7,py(value),str(value),15,GOLD if value==.05 else DIM,False,'rm')
        for val,txt in ticks:put(d,px(val),868,txt,16,DIM,False,'mm')
        for val,col in markers:
            d.line((px(val),by,px(val),by+bh),fill=col,width=2)
        points=[(px(t),py(float(y)))for t,y in zip(visual,samples)]
        d.line(points,fill=color,width=3,joint='curve')
        if fall and j==0:
            x1,y1=points[-1]
            d.ellipse((x1-5,y1-5,x1+5,y1+5),fill=RED)
        if not fall:
            for idx,(x1,y1) in enumerate(points):
                if idx%10==0:d.ellipse((x1-4,y1-4,x1+4,y1+4),fill=BLUE,outline=BG,width=1)
                if samples[idx]>.05:d.ellipse((x1-3,y1-3,x1+3,y1+3),fill=RED)
        v['area']=(bx,by,bw,bh,ymax)
    put(d,30,914,'D57 刚地仿真记录  /  500 Hz 姿态离线重绘  ·  原速 25 fps  ·  镜头跟随机身  ·  足力条为近 40 ms 的单脚峰值，量程 350 N',16,DIM)
    put(d,30,937,('静态曲线覆盖该侧全部有效记录。黄线为停令与放行，蓝线为首个换支。倾角为躯干竖轴相对世界竖直方向的夹角。' if fall else
        '静态曲线对齐放行前最后 200 ms。实线为 500 Hz 记录，蓝点为 50 Hz 采样，橙点为超限样本。速度时钟与上方视频同步。'),16,DIM)
    return pic

def paint(bg,pair,n):
    pic=bg.copy();d=ImageDraw.Draw(pic)
    a=pair[0]['s'];go=a['restart']*10; stop=a['stop']*10
    t=n/500
    phase='接近' if n<stop else '制动' if n<go else '放行后'
    put(d,1410,33,f"{phase}     {t:05.2f} s     距放行 {(n-go)/500:+.2f} s",21,GOLD if n<go else GREEN,True,'rm')
    tx=30+t/12*1380
    d.ellipse((tx-7,71,tx+7,85),fill=INK)
    for j,v in enumerate(pair):
        x=X[j];s=v['s'];C=(RED,GREEN)[j];r=v['r'];k=min(n,len(r));idx=k-1
        with Image.open(v['folder']/f'{k:04d}.png') as frame:
            pic.paste(frame,(x,171))
        done=bool(s['fall_late']) and n>=len(r)
        if done:
            d.rectangle((x,171,x+WIDTH-1,212),fill='#77352D')
            put(d,x+14,191,f"跌倒判据触发  {len(r)/500:.2f} s    ·    末帧停留",19,INK,True)
        elif k>=go+s['first_exchange_ms']//2:
            d.rounded_rectangle((x+10,181,x+207,212),radius=7,fill=BG)
            put(d,x+20,196,f"首换支  +{s['first_exchange_ms']} ms",16,BLUE,True)
        if a['kind']=='stop' and go-100<=k<=go:
            d.rounded_rectangle((x+10,181,x+214,212),radius=7,fill=BG)
            put(d,x+20,196,'停稳考核窗口',16,GOLD,True)
        put(d,x+15,563,f"机身高  {r[idx,2]*100:4.1f} cm",18)
        put(d,x+228,563,f"倾角  {v['tilt'][idx]:4.1f}°",18)
        put(d,x+WIDTH-14,563,f"水平速度  {v['speed'][idx]:.4f} m/s",18,INK,False,'rm')
        start=max(0,k-20)
        bars=r[start:k,22:26].max(axis=0)
        for l,y in enumerate(bars):
            x0=x+16+164*l; tint=BLUE if l in (0,3) else GREEN
            put(d,x0,601,['左前','右前','左后','右后'][l],16,tint)
            put(d,x0+142,601,f'{y:.0f} N',16,INK,False,'rm')
            d.rectangle((x0,621,x0+142,628),fill=LINE)
            if y>0:d.rectangle((x0,621,x0+int(142*min(1.,y/350.)),628),fill=tint)
        bx,by,bw,bh,ymax=v['area']
        timebar=k/6000 if a['kind']=='fall' else (k-go+100)/100
        if 0<=timebar<=1:
            cursor=round(bx+bw*timebar)
            d.line((cursor,by,cursor,by+bh),fill=INK,width=2)
    return pic

def main():
    path=Path(sys.argv[1]);z=np.load(path/'pairs.npz');meta=json.loads(z['manifest'].item())
    target=Path(__file__).resolve().parents[2]/'results/terrain_memory/p07/review/video'
    target.mkdir(exist_ok=True,parents=True)
    kset=([int(x) for x in sys.argv[2:]] or list(range(1,6)))
    manifest=dict(source_archive_sha256=sha(path/'pairs.npz'),xml_sha256=XML_SHA,video_fps=25,trace_hz=500,
                  note='Rendered logged states at native speed. Failure side held after termination. No post-reset playback.',
                  comparisons=meta,videos=[])
    for i in kset:
        pair=open_pair(path,z,meta,i);bg=base(pair,i)
        a=pair[0]['s']
        name=f"{i:02d}-{a['kind']}-{a['panel']}-{a['world']}.mp4"
        f=target/name
        t=time.time()
        if os.environ.get('P07_REPLAY_TEST')=='1':
            step=((a['valid_samples'] if a['fall_late'] else a['restart']*10)+19)//20*20
            img=paint(bg,pair,step)
            img.save(path/f'check{i}.png')
            continue
        ff=imageio_ffmpeg.get_ffmpeg_exe()
        pipe=sp.Popen([ff,'-loglevel','error','-threads','1','-filter_threads','1','-f','rawvideo','-pix_fmt','rgb24',
            '-s',f'{W}x{H}','-framerate','25','-i','-','-an','-c:v','libx264','-threads','1','-preset','veryfast','-crf','16',
            '-pix_fmt','yuv420p','-movflags','+faststart','-y',str(f)],stdin=sp.PIPE)
        for step in range(20,6001,20):
            pipe.stdin.write(paint(bg,pair,step).tobytes())
        pipe.stdin.close()
        assert pipe.wait()==0
        cap=cv2.VideoCapture(str(f))
        assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS)==25 and cap.get(cv2.CAP_PROP_FRAME_COUNT)==300
        number=0
        while True:
            ok,img=cap.read()
            if not ok:break
            assert img.shape[:2]==(H,W)
            if number in [5,round(a['restart']/2),round(a['first']/2),299]:
                cv2.imwrite(str(path/f'video{i}-{number}.jpg'),img)
            number+=1
        cap.release()
        assert number==300
        manifest['videos'].append(dict(pair=i,name=name,sha256=sha(f),bytes=f.stat().st_size,decoded_frames=number,camera_deg=YAW[i-1]))
        print(name,number,f.stat().st_size,round(time.time()-t,1),flush=True)
    if len(manifest['videos'])==5:
        (target/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=1)+'\n',encoding='utf8',newline='\n')

if __name__=='__main__':
    main()
