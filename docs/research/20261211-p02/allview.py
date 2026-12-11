from charts import *
def allview():
 im=Image.new('RGB',(2140,1950),pale);draw=ImageDraw.Draw(im)
 txt(draw,40,50,'11 对分支的落脚和返程',43,ink,True)
 txt(draw,2100,50,'P01     A  ·  全部 22 支',29,sub,False,'rm')
 for k,(h,col)in enumerate((('保留历史   loaded',teal),('重置历史   fresh',blue))):
  txt(draw,718+940*k,120,h,29,col,True,'mm')
  for idx,t in enumerate(('7.398 秒','7.898 秒','末帧')):
   txt(draw,410+940*k+310*idx,168,t,25,sub,False,'mm')
 for idx,row in enumerate(csv.DictReader(open(out/'pairs.csv'))):
  mode=row['mode']; key=row['parent']; root=Path('p01-v1-'+key); y=205+idx*147
  gname={'0':'直接重踩','1':'保护','3':'绕行'}[mode]
  txt(draw,132,y+47,key[1:7]+' / '+key[9:14],25,ink,True,'mm')
  txt(draw,132,y+91,gname,24,sub,False,'mm')
  for k,history in enumerate(('loaded','fresh')):
   folder=root/(history+'-'+mode+'-frames')
   for col,frame in enumerate((14,21,37)):
    image=Image.open(folder/('%03d.jpg'%frame))
    crop=(710,130,1210,362)if frame!=37 else (0,125,640,422)
    shot=image.crop(crop).resize((300,139),Image.Resampling.LANCZOS)
    im.paste(shot,(256+940*k+310*col,y))
 txt(draw,40,1870,'前两列取跟随视角，末列取全景。视频可核对姿态和大致路线，足印交叠与承载持续时间见原生采样表。',28,sub)
 im.save(out/'all-pairs.jpg',quality=88,optimize=True)
allview()
