from audit import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
@lru_cache(None)
def font(z,b):
 return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',z,index=2)
ink='#162B40';sub='#446279';pale='#ECF3F7';grid='#CADAE5'; teal='#007767';rose='#B34927';blue='#1D5FA8'
def txt(draw,xx,yy,s,z=25,c=ink,b=False,a='lm'):
 draw.text((xx,yy),str(s),font=font(z,b),fill=c,anchor=a)
def contact_sheet(key,stamps):
 root=Path('p01-v1-'+key); subkey=key[1:7]+' / '+key[9:14]
 is3='803' in key
 title='保护让右后足晚半秒踩回旧印' if is3 else '保护让右后足擦过旧印边缘'
 im=Image.new('RGB',(1920,1810),pale);g=ImageDraw.Draw(im)
 txt(g,42,48,title,46,ink,True)
 txt(g,1870,49,subkey+'     A  ·  loaded',32,sub,True,'rm')
 txt(g,45,109,'跟随视角取自发布视频。每格下方按同一物理时刻的控制记录画出右后足。足印比例采用水平投影，离地时也可能很高。',26,sub)
 for j,(mode,name,col) in enumerate(zip((0,1,3),['直接重踩','保护','绕行'],[teal,rose,blue])):
  who='loaded-'+str(mode);d=root/(who+'-frames')
  ctrl=np.load(root/who/'trajectory.npz')['control'].astype(float)
  rec=read(root/who/'result.json');target=rec['registered_target']
  h=read(d/'stats.json')
  x=160+580*j
  g.rounded_rectangle((x,159,x+557,218),10,fill=col)
  txt(g,x+278,187,name,30,'white',True,'mm')
  for i,frame in enumerate(stamps):
   yy=233+i*358
   t=h['subset_t'][frame]
   a=nearest(ctrl,t);assert abs(a[0]-t)<.00001
   geom=area(a[None,71:73],np.array(target['rectangles']))[0]
   g.rounded_rectangle((x,yy,x+557,yy+346),12,fill='white')
   if j==0:
    txt(g,80,yy+144,f'{t:.3f}',34,ink,True,'mm')
    txt(g,80,yy+192,'秒',25,sub,False,'mm')
   img=Image.open(d/('%03d.jpg'%frame)).crop((710,127,1210,393)).resize((475,253),Image.Resampling.LANCZOS)
   im.paste(img,(x+41,yy+2))
   g.line((x+18,yy+254,x+539,yy+254),fill=grid,width=2)
   dx,dy=1000*(a[71:73]-np.array(target['xy']))
   # Local plan-view inset at constant scale, old footprint and sole as squares.
   cx=x+155;cy=yy+299;s=1.18;pad=half*1000*s
   g.rectangle((cx-pad,cy-pad,cx+pad,cy+pad),fill='#FFDBA6',outline='#AF6721',width=2)
   u,v=cx+dx*s,cy-dy*s
   g.rectangle((u-pad,v-pad,u+pad,v+pad),outline=col,width=4)
   txt(g,x+532,yy+278,('右后足  %.1f N'%max(0.,a[85])),25,col if a[85]>=1 else sub,True,'rm')
   txt(g,x+532,yy+319,'投影重叠  %.1f%%'%(100*geom),23,sub,False,'rm')
 txt(g,43,1700,'小图中的橙色块示意右前足旧印中心，空框为右后足，朝右为前进。数值按已登记的完整旧印并集重算。',25,sub)
 msg='7.798 秒已对准却未承载。7.832 秒已承载，仍需等到 7.8446 秒才满连续 40 毫秒。' if is3 else '7.898 秒右后足承载 45.6 N。保护分支的受载重叠峰值为 18.8%，低于登记的 20% 门槛。'
 txt(g,43,1761,msg,29,ink,True)
 im.save(out/('video-'+key[1:7]+'.jpg'),quality=91,subsampling=0,optimize=True)
if __name__=='__main__':
 for k,stamps in [('m630803-s63092-A',[14,18,19,21]),('m630802-s63091-A',[10,14,15,21])]:
  if Path('p01-v1-'+k+'/loaded-1-frames/stats.json').exists():contact_sheet(k,stamps)
