"""PC MuJoCo 3.2.3 visual-only replay. No physics integration or controller calls."""
import sys,os,subprocess,time
from pathlib import Path
import numpy as np, mujoco as mj,imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
private=Path(sys.argv[1]).resolve()
out=Path(__file__).resolve().parents[2]/'results/terrain_memory/p06/night'
os.chdir(private)
xml=Path('G1-project-go2.xml').read_text().replace('/root/autodl-tmp/MCP-RL/work/assets/go2/assets/','assets/')
Path('display.xml').write_text(xml)
model=mj.MjModel.from_xml_path('display.xml')
data=mj.MjData(model);model.vis.quality.offsamples=2
z=np.load('clips.npz')
W=560;H=280;fps=25
def font(px,b=0):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',px)
title,small,detail,normal,head=font(23,1),font(16),font(18),font(20,1),font(26,1)
titles={'direct':'组合扰动    7813  /  场景 333','turn':'组合扰动    7816  /  场景 324','05':'05    短制动后重新起步','49':'49    长停后重新起步','new':'93 与 96    固定和自适应的差别','walk':'刚地步态    7814  /  场景 '+str(int(z['gait_id']))}
panels={'direct':['辅助预测  ·  不再转向','同一策略  ·  立即转向','同一策略  ·  推迟 0.6 秒','只学行走  ·  不再转向'],'turn':['奖励换支  ·  立即转向','同一策略  ·  推迟 0.6 秒','同一策略  ·  不再转向','只学行走  ·  立即转向'],'05':['原力觉控制','受限载荷转移','提前固定减速','提前自适应'],
        '49':['受限载荷转移','第五摆起固定减速','提前固定减速','提前自适应'],
        'new':['93 偏载  ·  提前固定','93 偏载  ·  提前自适应','96 低摩擦偏载  ·  提前固定','96 低摩擦偏载  ·  提前自适应'],
        'walk':['只学行走','奖励交替承重','辅助预测足力','奖励 + 预测']}
ink='#eff6fa';muted='#b6c9d4'
colors=['#e6b67a','#ff9584','#67dacf','#92c1ff']
cam=mj.MjvCamera()
mj.mjv_defaultCamera(cam)
cam.azimuth=112;cam.elevation=-17;cam.distance=1.06
def render(tag):
    data4=[z[tag+str(j)]for j in range(4)]
    walk=tag in ('walk','turn','direct');stop,b=map(int,z[tag+'0times'])
    start=stop-500 if walk else 0
    end=b+(1600 if tag in ('turn','direct') else 1200) if walk else len(data4[-1])
    output=out/('replay-'+tag+'.mp4')
    writer=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1168x852','-r',str(fps),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart','-y',str(output)],stdin=subprocess.PIPE)
    t=time.time()
    with mj.Renderer(model,height=H,width=W) as ren:
        for frame,lo in enumerate(range(start,end,20)):
            k=min(end,lo+20)-1
            pic=Image.new('RGB',(1168,852),'#0f2031')
            d=ImageDraw.Draw(pic)
            d.text((20,10),titles[tag],font=head,fill=ink)
            phase='走近' if k<stop else '制动 / 禁步' if k<b else '放行后'
            d.text((1144,14),f'{phase}      距放行 {(k+1-b)/500:+.2f} s',font=normal,anchor='ra',fill='#ffde92' if k<b else '#68ead2')
            ref=data4[-1][k,:3].copy()
            if tag in ('turn','direct'):ref=np.mean([a[min(k,len(a)-1),:3]for a in data4],axis=0)
            for j,series in enumerate(data4):
                left=16+(j%2)*576;top=56+(j//2)*374
                v=min(k,len(series)-1);r=series[v];done=k>=len(series)
                data.qpos[:]=r[:19]
                mj.mj_forward(model,data)
                cam.lookat[:]=[ref[0],ref[1],.20]
                if tag=='direct':cam.lookat[:]=[r[0],r[1],.20]
                if tag=='new':cam.lookat[:]=[data4[2*(j//2)][v,0],data4[2*(j//2)][v,1],.20]
                ren.update_scene(data,camera=cam)
                pic.paste(Image.fromarray(ren.render()),(left,top+36))
                d.rectangle((left,top+1,left+5,top+28),fill=colors[j])
                d.text((left+14,top),panels[tag][j],font=title,fill=colors[j])
                if done:
                    d.rectangle((left,top+254,left+W,top+316),fill='#742934')
                    d.text((left+16,top+267),'跌倒判据触发    末帧停留' if walk else '非足接触 / 跌倒终止    末帧停留',font=normal,fill=ink)
                if walk:
                    speed=float(np.linalg.norm(r[19:21]))
                    val='瞬时平面速度  %.3f m/s'%speed
                    tail='足力峰值  %.0f N'%series[start:v+1,22:].max()
                    if k>=b:
                        m=z[tag+str(j)+'outcome']
                        tail=('停令末速合格' if m[0] else '停令末速超限') if tag in ('turn','direct') else ('停稳通过' if m[0] else '未停稳')
                        if k>=b+500:tail+='    换支 %d 次'%m[1]
                else:
                    val='机身高  %.1f cm'%(100*r[2])
                    tail='单脚峰值至今  %.1f N'%series[:v+1,22:].max()
                d.text((left+3,top+322),val,font=detail,fill=ink)
                d.text((left+W-2,top+322),tail,font=detail,fill=ink,anchor='ra')
                bars=series[max(start,v-19):v+1,22:].max(axis=0)
                for h,x in enumerate(bars):
                    x0=left+140*h
                    d.rectangle((x0,top+354,x0+132,top+359),fill='#425871')
                    d.rectangle((x0,top+354,x0+int(132*min(x/350.,1)),top+359),fill=colors[j])
            desc='500 Hz 记录，末 200 ms 速度须 ≤ 0.05 m/s' if walk else '5 kHz 足力取峰，地面为示意，未重算动力学'
            d.text((16,812),'D57 仿真轨迹回放  /  原速 25 帧      '+desc+'      下条依次为左前、右前、左后、右后足近 40 ms 峰值，上限 350 N',font=small,fill=muted)
            if frame in (0,30,70,100,135) or k==end-1:pic.save(private/(tag+str(frame)+'.jpg'),quality=91)
            writer.stdin.write(pic.tobytes())
    writer.stdin.close()
    assert writer.wait()==0
    print(tag,output.stat().st_size,round(time.time()-t,1),flush=True)
for tag in (sys.argv[2:] or ['05','49','new','walk','turn','direct']):render(tag)
