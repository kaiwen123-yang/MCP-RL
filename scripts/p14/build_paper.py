"""Vector figures and paginated layout for the English development manuscript."""
from .common import *
from . import walk_video
from pathlib import Path
import numpy as np, csv, html, json, re
import markdown

HERE=ROOT/'docs/research/20261227-motion/iros'
FIG=HERE/'figures'
INK='#133242'
TEAL='#00796c'
RUST='#ba4921'
GRAY='#607882'
LINE='#cfdbdc'


class Plot:
    def __init__(self,w,h):
        self.obj=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><rect width="{w}" height="{h}" fill="#f6f8f7"/>']

    def text(self,x,y,s,c=INK,z=13,a='start',wt=400):
        self.obj.append(f'<text x="{x}" y="{y}" text-anchor="{a}" fill="{c}" font-family="Arial, sans-serif" font-size="{z}" font-weight="{wt}">{html.escape(str(s))}</text>')

    def line(self,x1,y1,x2,y2,c=LINE,width=1,dash=False):
        self.obj.append(f'<path d="M{x1} {y1} L{x2} {y2}" fill="none" stroke="{c}" stroke-width="{width}" stroke-dasharray="{"4 4" if dash else "none"}"/>')

    def rect(self,x,y,w,h,fill):
        self.obj.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{fill}"/>')

    def point(self,x,y,c,r=3):
        self.obj.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')

    def end(self,name):
        self.obj.append('</svg>');(FIG/(name+'.svg')).write_text('\n'.join(self.obj)+'\n')


def clock():
    q=Plot(440,206)
    q.text(18,23,'Observation and commitment',INK,16,wt=700)
    q.text(18,46,'Loading opportunity',GRAY)
    q.line(20,72,418,72,INK,1.5)
    for i,label in enumerate(['0','2','4','6','8','10','12']):
        x=33+61*i
        q.line(x,68,x,77,INK,1.7)
        q.text(x,95,label+(' ms' if i==6 else ''),INK,13,'middle')
    for x in [94,216]:q.point(x,72,TEAL,5)
    q.text(154,61,'New packets',TEAL,14,'middle',700)
    q.line(277,30,277,183,RUST,1.5,True)
    q.text(286,42,'Decision',RUST,14,wt=700)
    q.rect(20,108,242,26,'#cce8e1')
    q.text(30,126,'Natural loading or bounded test',INK,13,wt=600)
    q.rect(286,108,139,26,'#f3dfd3')
    q.text(355,126,'Select option','black',13,'middle',600)
    q.rect(20,145,405,27,INK)
    q.text(222,163,'Continuous support checks and joint control','white',13,'middle',600)
    q.text(18,193,'An earlier release can close the decision window.',GRAY,13)
    q.end('clock')


def speeds():
    p=ROOT/'results/terrain_memory/p14/contact-20261226/w2-paired.csv'
    with p.open()as f:
        t=[r for r in csv.DictReader(f)if r['metric']=='qualified'and r['reference']=='both'
           and r['variant']=='period'and r['group'].startswith('speed=')]
    check(len(t)==4,'speed data')
    q=Plot(440,222)
    q.text(14,22,'Strict success difference',INK,16,wt=700)
    q.text(425,22,'percentage points',GRAY,12,'end')
    X=lambda x:112+19.3*x
    for v in (0,3,6,9,12):
        q.line(X(v),38,X(v),184,INK if v==0 else LINE,1.,v==0)
        q.text(X(v),205,str(v),GRAY,13,'middle')
    for j,r in enumerate(t):
        y=54+38*j
        mid,lo,hi=[float(r[k])*100 for k in ['difference','lower','upper']]
        q.text(14,y+4,r['group'].split('=')[1]+' m/s',INK,13)
        q.line(X(lo),y,X(hi),y,TEAL,2)
        for x in [lo,hi]:q.line(X(x),y-5,X(x),y+5,TEAL,2)
        q.point(X(mid),y,TEAL,5)
        q.text(423,y+5,f'{mid:+.2f}',INK,14,'end',700)
    q.end('speeds')


def release():
    s=walk_video.track(16277,'t4w','period')
    file=walk_video.SRC/s['job']/'t4w_period.npz'
    with np.load(file)as z:
        signal=z['loads'][:,3];estimate=z['estimate'][:,7]
    index=int(s['lifts'][s['lifts'][:,7]==0,0][0])
    check(index==1994 and signal[index-1]==0,'event')
    q=Plot(440,260)
    q.text(16,23,'Right hind load (N)',INK,16,wt=700)
    q.text(421,22,'Event at 3.988 s',RUST,13,'end',600)
    q.text(48,44,'●  Simulated',TEAL,14);q.text(177,44,'○  Estimated',RUST,14)
    X=lambda x:46+(x+9)*22.6
    high=max(100,20*np.ceil(max(max(signal[index-9:index+8]),max(estimate[index-9:index+8]))/20))
    Y=lambda y:211-y/high*148
    for v in np.linspace(0,high,5):
        q.line(44,Y(v),411,Y(v))
        q.text(35,Y(v)+4,f'{v:.0f}',GRAY,12,'end')
    for x in (-8,-4,0,4):q.text(X(x),231,str(x*2),INK,12,'middle')
    q.text(223,251,'Time from liftoff (ms)',GRAY,13,'middle')
    q.line(X(0),55,X(0),218,INK,1.2,True)
    q.line(44,Y(14.917486),411,Y(14.917486),GRAY,.9,True)
    for a,color in ((estimate,RUST),(signal,TEAL)):
        for i in range(-9,8):
            if i>-9:q.line(X(i-1),Y(a[index+i-1]),X(i),Y(a[index+i]),color,1.9)
            q.point(X(i),Y(a[index+i]),color,3.)
            if color==RUST:q.point(X(i),Y(a[index+i]),'white',1.6)
    q.end('release')


def render():
    FIG.mkdir(exist_ok=True,parents=True)
    clock();speeds();release()
    src=(HERE/'paper.md').read_text()
    pages=src.split('<!-- page -->')
    parts=[]
    def md(s):return markdown.markdown(s.strip(),extensions=['tables'])
    for i,z in enumerate(pages):
        a,b=z.split('<!-- column -->');top=''
        if i==0:
            t,a=a.split('<!-- title-end -->')
            top='<div class="title">'+md(t)+'</div>'
        body='<section><header>MCP-RL &nbsp; / &nbsp; Go2 locomotion &nbsp; • &nbsp; Development study <span>Control &amp; estimation</span></header>'
        body+=top+f'<div class="cols"><article>{md(a)}</article><article>{md(b)}</article></div>'
        body+=f'<footer>Working manuscript &nbsp; / &nbsp; Simulation with external measurement comparisons <span>{i+1} &nbsp; / &nbsp; {len(pages)}</span></footer></section>'
        parts.append(body)
    out='<!doctype html><html lang="en"><meta charset="utf-8"><title>When Can Contact Information Improve Support Transfer in Blind Quadruped Locomotion?</title><style>'+(ROOT/'scripts/p14/paper.css').read_text()+'</style><body>'+''.join(parts)+'</body></html>'
    for name in ('clock','speeds','release'):
        svg=(FIG/(name+'.svg')).read_text()
        out=re.sub('<img [^>]*src="figures/'+name+'.svg"[^>]*>',lambda m:svg,out)
    path=ROOT/'work/study28/paper.html'
    path.write_text(out)
    print('pages',len(parts),'words',len(src.split()),'bytes',len(out),'vectors',out.count('<svg'))


if __name__=='__main__':render()
