"""Build the supplementary research PDF source from the compact evidence (no simulator required)."""
from pathlib import Path
from urllib.parse import urljoin
import csv,html,math,re,json
from hashlib import sha256
import numpy as np
import markdown
from .common import ROOT,read,check
from .build_paper import Plot,INK,TEAL,RUST,GRAY,LINE,FIG,HERE
from .motion_export import OUT
GH='https://github.com/kaiwen123-yang/MCP-RL/blob/main/'


def records(name):
    with (OUT/name).open(encoding='utf8')as f:return list(csv.DictReader(f))


def guard():
    v=read(OUT/'u5/early/guard.json');row=v['paths'][0]
    data=np.array(row['actual'])
    b,l=row['decision'],row['first_lift']
    check((b,l)==(1821,1835) and (data[b-v['start'],[1,2]]==0.).all(),'load example')
    check(abs(data[l-v['start'],1]-42.65)<.01,'release')
    q=Plot(440,261);q.text(18,24,'Load on the receiving feet',INK,16,wt=700)
    q.text(418,24,'Simulated force (N)',GRAY,12,'end')
    start=b-5;end=l+6
    x=lambda j:44+(j-start)*366/(end-start)
    y=lambda f:199.-f*118./320.
    q.rect(x(b),71,x(l)-x(b),128,'#e4f2ef')
    for a in [0,80,160,240,320]:
        q.line(44,y(a),410,y(a));q.text(35,y(a)+4,str(a),GRAY,12,'end')
    for j in [start,b,b+7,l,end]:q.text(x(j),217,f'{(j-b)*2:+d}'if j!=b else '0',GRAY,12,'middle')
    for j,name,col in [(b,'Select',RUST),(l,'Lift',TEAL)]:
        q.line(x(j),56,x(j),199,col,1.4,True);q.text(x(j),50,name,col,14,'middle',700)
    q.text((x(l)+x(b))/2,67,'28 ms',INK,14,'middle',700)
    for j,col in [(1,TEAL),(2,'#75548a')]:
        series=data[:,j]
        for t in range(start,end+1):
            v1=series[t-v['start']]
            check(0<=v1<=320.,'load plot range')
            if t>start:q.line(x(t-1),y(series[t-1-v['start']]),x(t),y(v1),col,2.)
            q.point(x(t),y(v1),col,2.65)
    q.text(18,244,'Right fore',TEAL,13,wt=700);q.text(114,244,'Left hind','#75548a',13,wt=700)
    q.text(418,244,'Time from selection (ms)',GRAY,12,'end')
    q.end('s-load')


def queue():
    rows=records('opening/counts.csv')
    table={(r['clock'],r['program']):int(r['strict'])for r in rows if
         r['lane']=='w4'and r['split']=='speed=0.9'and r['n']=='72' }
    check(len(table)==12,'clock grid')
    q=Plot(440,270);q.text(16,23,'Strict passes at 0.9 m/s',INK,16,wt=700)
    q.text(420,23,'72 assignments',GRAY,12,'end')
    q.text(16,46,'Swing / overlap (ms)',GRAY,12)
    q.point(202,42,TEAL,4);q.text(213,46,'Immediate',TEAL,13)
    q.point(316,42,RUST,4);q.text(326,46,'2 ms delay',RUST,13)
    x=lambda v:105.+v*4.15
    for v in [0,12,24,36,48,60,72]:
        q.line(x(v),58,x(v),232,LINE)
        q.text(x(v),253,str(v),GRAY,12,'middle')
    for j,(k,label)in enumerate([('short','152 / 24'),('swing','200 / 24'),('overlap','152 / 50'),
                                 ('middle','176 / 38'),('period','200 / 50')]):
        y=74+j*36;u=table['clean',k];v=table['fifo',k]
        q.text(16,y+4,label,INK,14,wt=700 if j==4 else 400)
        q.line(x(u),y,x(v),y,'#a0b8be',2.)
        q.point(x(u),y,TEAL,4.8);q.point(x(v),y,RUST,4.8)
        q.text(x(v)-10,y+4,str(v),RUST,13,'end',600)
        q.text(x(u)+10,y+4,str(u),TEAL,13,'start',600)
    q.end('s-queue')


def seed():
    rows=records('e4/crossed.csv')
    q=Plot(440,237);q.text(16,22,'Extra supervision versus history',INK,16,wt=700)
    q.text(16,45,'Difference in force RMSE (N)',GRAY,13)
    x=lambda v:215.+v*433.
    for v in [-.4,-.2,0,.2,.4]:
        q.line(x(v),72,x(v),201,GRAY if not v else LINE,1,not v)
        q.text(x(v),219,str(v),GRAY,12,'middle')
    for j,ctrl in enumerate(['no_veto','archive']):
        r=next(r for r in rows if r['controller']==ctrl and r['reference']=='history'and r['metric']=='load_pred')
        y=91+j*73
        q.text(16,y-25,['Without veto','With original veto'][j],INK,13,wt=600)
        q.text(419,y-25,'Mean '+format(float(r['mean']),'+.3f'),INK,13,'end',600)
        for k,col,width in [('crossed','#8ba5ad',5.),('parent',INK,7.)]:
            q.line(x(float(r[k+'_low'])),y,x(float(r[k+'_high'])),y,col,width)
        for v in json.loads(r['seed_means']):
            q.point(x(v),y+14,TEAL if v<0 else RUST,4.)
    q.end('s-seeds')


def external():
    vals=records('k6/windows.csv')
    rows=[r for r in vals if r['trial']=='8'and r['ticks']=='100']
    check(len(rows)==1374,'L8')
    q=Plot(440,270)
    q.text(16,22,'One record, two force readouts',INK,16,wt=700)
    q.text(415,22,'L8',GRAY,13,'end')
    q.text(16,45,'Chord speed (m/s)',GRAY,12)
    q.text(16,247,'Optical reference',INK,13,wt=600)
    q.text(146,247,'Endpoint',TEAL,13,wt=600);q.text(235,247,'Force-only correction',RUST,13,wt=600)
    x=lambda t:38+t
    mx=max(float(r[k])for k in ['marker_mps','right','force_only']for r in rows)
    high=max(math.ceil(mx),5)
    y=lambda v:191-121*v/high
    for num in np.linspace(0,high,6):
        q.line(38,y(num),394,y(num),LINE)
        q.text(31,y(num)+3,f'{num:g}',GRAY,12,'end')
    for t in range(0,351,70):q.text(x(t),211,str(t),GRAY,12,'middle')
    q.text(421,211,'s',GRAY,12,'end')
    q.line(x(218.408),57,x(218.408),191,RUST,1.4,True)
    q.text(x(218.408)-7,62,'Vertical estimate > 1 m/s',RUST,12,'end',600)
    for name,col in [('force_only',RUST),('right',TEAL),('marker_mps',INK)]:
        # Preserve the complete time axis. Draw points only, never interpolate through missing windows.
        points=' '.join(f'M{x(.002*int(r["start_tick"])+.1):.2f} {y(float(r[name])):.2f}h.15'for r in rows)
        q.obj.append(f'<path d="{points}" fill="none" stroke-linecap="round" stroke="{col}" stroke-width="{1.25 if name=="marker_mps" else 2.25}"/>')
    q.end('s-external')


def render():
    for f in [guard,queue,seed,external]:f()
    src=(HERE/'supplement.md').read_text()
    css=(ROOT/'scripts/p14/paper.css').read_text()
    css+='body{font-size:11pt;line-height:1.42}article p:has(>em:only-child){font-size:9.7pt;line-height:1.34}table{font-size:9.8pt}section{height:296.8mm} h2{font-size:13pt} .eq span{padding-left:0} article p{hyphens:none} '
    def md(s):
        v=markdown.markdown(s.strip(),extensions=['tables'])
        def href(r):
            a=r.group(1)
            if not a.startswith('https://'):
                p=(HERE/a.split('#',1)[0]).resolve()
                check(p.is_file()and p.is_relative_to(ROOT),'target '+a)
                a=urljoin(GH+str(HERE.relative_to(ROOT))+'/',a)
            return 'href="'+a+'"'
        return re.sub('href="([^"]+)"',href,v)
    pages=src.split('<!-- page -->')
    out=['<!doctype html><html lang="en"><meta charset="utf-8"><title>Evidence for contact decisions under delay</title><style>'+css+'</style><body>']
    for page,p in enumerate(pages,1):
        heading=''
        if page==1:
            title,p=p.split('<!-- title-end -->')
            heading='<div class="title">'+md(title)+'</div>'
        a,b=p.split('<!-- column -->')
        row=f'<header>MCP-RL &nbsp; / &nbsp; Go2 locomotion <span>Supplementary methods and evidence</span></header>'+heading
        row+='<div class="cols"><article>'+md(a)+'</article><article>'+md(b)+'</article></div>'
        row+=f'<footer>IROS working manuscript &nbsp; / &nbsp; Development results <span>S{page} &nbsp; / &nbsp; S{len(pages)}</span></footer>'
        out.append('<section>'+row+'</section>')
    text=''.join(out)+'</body></html>'
    for name in ['s-load','s-queue','s-seeds','s-external']:
        f=FIG/(name+'.svg')
        text=re.sub('<img [^>]*src="figures/'+name+'.svg"[^>]*>',lambda m:f.read_text(),text)
    check('<img 'not in text and text.count('<svg')==4,'figures')
    path=ROOT/'work/study28/supplement.html'
    path.write_text(text)
    print(len(pages),'pages',len(src.split()),'words',sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    render()
