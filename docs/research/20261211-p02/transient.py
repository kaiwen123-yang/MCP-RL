from charts import *
def overlay():
 im=Image.new('RGB',(1920,1270),pale);g=ImageDraw.Draw(im)
 txt(g,47,56,'首次入格后，多久才算持续复载？',50,ink,True)
 txt(g,46,124,'横轴从同一对中较早的首次入格开始。曲线为 5 kHz 右后足法向力，色带为受载且重叠至少 20% 的原生采样点。',29,sub)
 for j,(key,arm)in enumerate([('m630802-s63091-A',0),('m630803-s63092-A',1)]):
  x=40+933*j;y=183
  root=Path('p01-v1-'+key);rec=read(root/'receipt.json')
  g.rounded_rectangle((x,175,x+904,1102),22,fill='white')
  txt(g,x+38,y+48,('直接重踩' if arm==0 else '保护')+'    '+key[1:7]+' / '+key[9:14],35,ink,True)
  items=[]
  for k,history in enumerate(('loaded','fresh')):
   who=history+'-'+str(arm)
   b=next(v for v in rec['branches']if v['history']==history and v['mode']==arm)
   r=read(root/who/'result.json')
   c=np.load(root/who/'trajectory.npz')['control'].astype(float)
   data,n=native(root,who,b,c,r)
   items.append((data,n))
  ref=min(d['grid_s'] for d,n in items)
  txt(g,x+40,y+112,'零点为 %.4f 秒'%ref,25,sub)
  for k,(data,n)in enumerate(items):
   t,w,f,z,sig,xy=n; col=(teal,blue)[k]
   rel=1000*(t-ref)
   yy=y+215+307*k
   txt(g,x+41,yy-39,('保留历史  loaded','重置历史  fresh')[k],24,col,True)
   txt(g,x+851,yy-39,'首段 %d 点     满 201 点时 %.4f 秒'%(data['first_run_points'],data['confirm_s']),23,ink,False,'rm')
   def px(tm):return x+110+(tm+5)*8.55
   def py(N):return yy+147-147*N/120
   for i in range(0,81,20):
    g.line((px(i),py(0)+37,px(i),py(120)),fill=grid,width=2)
    txt(g,px(i),py(0)+62,str(i),21,sub,False,'mm')
   for i in (0,60,120):
    g.line((px(-5),py(i),px(82),py(i)),fill=grid,width=2)
    txt(g,x+91,py(i),str(i),21,sub,False,'rm')
   cols=(rel>=-5)&(rel<=82)
   xx=rel[cols];ff=f[cols]
   assert max(ff)<120
   g.line([(px(a),py(b))for a,b in zip(xx,ff)],fill=col,width=4)
   for i,h in runs((z[cols]>=.2)):
    g.rectangle((px(xx[i]),py(0)+9,px(xx[h-1])+1.6,py(0)+31),fill=col)
   p=px((data['confirm_s']-ref)*1000)
   g.line((p,py(0)+32,p,py(120)),fill=rose,width=4)
   txt(g,x+25,py(60),'N',20,sub,False,'mm')
   txt(g,x+871,py(0)+62,'ms',21,sub,False,'mm')
  s=['首次入格后功差为正，按持续段起算则变负。','首次入格几乎同步，24 秒功差主要出在窗外。'][j]
  txt(g,x+449,y+827,s,29,ink,True,'mm')
  v=items[0][0];u=items[1][0]
  txt(g,x+449,y+879,'入格 400 ms   %+.4f J      持续段起点 400 ms   %+.4f J'%(v['grid_W400_J']-u['grid_W400_J'],v['onset_W400_J']-u['onset_W400_J']),24,sub,False,'mm')
 txt(g,48,1159,'橙线标示首个连续合格段的第 201 点，距该段起点 40 毫秒。入格要求右后足受力至少 1 N，足底与旧印所在单元相交。',26,ink)
 txt(g,48,1215,'功差为保留历史减重置历史，按各自事件时钟累计 12 关节绝对功。两动作均来自已完成记录，窗口只用于诊断。',25,sub)
 im.save(out/'contact-clock.png',optimize=True)
overlay()
