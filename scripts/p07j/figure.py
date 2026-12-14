"""Render the first complete feedback pair from event summaries only, on the PC."""
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

DEST = Path(__file__).resolve().parents[2]/'results/terrain_memory/p07j'
S = 2
INK = '#152E42'
LIGHT = '#DEE6EA'
GREY = '#51697C'
LOW = '#067868'
HIGH = '#B04329'
PAPER = '#FEFEFD'


def render():
    with (DEST/'feedback-events.csv').open(encoding='utf8') as stream:
        rows = {(r['arm'],int(r['order'])):r for r in csv.DictReader(stream)
                if r['parent']=='128' and r['card']=='short_brake'}
    if not all((arm,13) in rows for arm in ('one','two','base')):
        return
    for arm in ('one','two','base'):
        assert rows[arm,13]['incomplete']=='True' and not rows[arm,13]['old_4ms_Ns']
        assert max(range(1,11),key=lambda i:float(rows[arm,i]['old_4ms_Ns']))==9
    changes = []
    for i in range(1,13):
        a,b = rows['one',i], rows['two',i]
        assert a['old_pair']==b['old_pair']
        changes.append(((float(b['old_4ms_Ns'])-float(a['old_4ms_Ns']))*1000,
                        float(b['duration_ms'])-float(a['duration_ms'])))
    assert all(abs(a)<20 and abs(b)<30 for a,b in changes)
    im = Image.new('RGB',(S*1320,S*800),PAPER)
    c = ImageDraw.Draw(im)
    fonts = {}
    def label(x,y,text,n=19,color=INK,align='lm',bold=False):
        key = (n,bold)
        if key not in fonts:
            fonts[key] = ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',n*S)
        c.text((round(x*S),round(y*S)),text,font=fonts[key],fill=color,anchor=align)
    def rect(x,y,w,h,col):
        c.rectangle((round(x*S),round(y*S),round((x+w)*S),round((y+h)*S)),fill=col)
    def line(x,y,z,w,col=LIGHT,width=1):
        c.line((x*S,y*S,z*S,w*S),fill=col,width=round(S*width))
    label(55,41,'P07J    /    128 号短制动    /    逐摆对照',18,GREY,bold=True)
    label(55,94,'第九摆旧脚冲量降低，从起摆到接替多用 20 毫秒',36,bold=True)
    label(55,141,'同父仿真，按放行后的起摆序号对齐。柱高为双向减单向。',21,GREY)
    rect(948,130,17,17,LOW)
    label(976,139,'低于单向',18)
    rect(1107,130,17,17,HIGH)
    label(1135,139,'高于单向',18)
    line(55,176,1265,176)
    def x(i):
        return 161+(i-1)*95
    for n,title,zero,limit,height in [
            (0,'旧支撑脚最大 4 ms 冲量差（mN·s）',340,20,85),
            (1,'从起摆到持续承重确认的时长差（ms）',590,30,85)]:
        label(55,210+250*n,title,22,bold=True)
        for side in (-1,0,1):
            y = zero-side*height
            line(112,y,1255,y,'#8CA0AD' if side==0 else LIGHT,1.4 if side==0 else 1)
            label(93,y,('0' if not side else f'{side*limit:+}'),16,GREY,'rm')
        for i,pair in enumerate(changes,1):
            v = pair[n]
            mid = x(i)
            tip = zero-height*v/limit
            col = LOW if v<0 else HIGH if v>0 else GREY
            if v:
                rect(mid-21,min(zero,tip),42,abs(zero-tip),col)
            else:
                line(mid-21,zero,mid+21,zero,GREY,2)
            label(mid,tip-15 if v>=0 else tip+15,f'{v:+.1f}' if v else '0',17,col,'mm',bold=i in (9,11))
    label(94,704,'摆次',18,GREY,'rm')
    for i in range(1,13):
        label(x(i),704,str(i),19,INK,'mm',bold=i in (9,11))
    for y in (255,505):
        for j in range(y,y+170,9):
            line(x(10)+47,j,x(10)+47,j+4,GREY)
    line(55,736,1265,736)
    label(55,766,'虚线标出前十摆的统计边界。第 11 摆双向组冲量高于单向组。两臂第 13 摆均因观察不足而留空。',18,GREY)
    im.save(DEST/'feedback-128.png',optimize=True)


if __name__=='__main__':
    render()
