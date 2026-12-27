"""Build the Chinese review from signed evidence and an explicitly dated live snapshot."""
from .common import *
from .motion_export import OUT,SOURCES
from . import contact_status
import json,csv,html,math,datetime,subprocess
import numpy as np

HERE=ROOT/'docs/research/20261227-motion'
OLDER=OUT.parent/'contact-20261226'
GH='https://github.com/kaiwen123-yang/MCP-RL'
REF=GH+'/blob/main/'
RES=REF+'results/terrain_memory/p14/'
DOC=REF+'docs/research/20261227-motion/'
AR='https://arxiv.org/abs/'
NAV={
    '项目':'README.md','三项定义':'../IROS.md','阶段详表':'phase-map.md','原矩阵':'../20261224-p14/after-06/experiments.md',
    '历史索引':'../20261226-p14/history.md','研究清单':'plans.csv','初始发布目录':'releases.csv','存储核验':'storage/README.md',
    '文献':'literature.md','消息与运动':'H4.md','K5':'K5.md','状态反例':'K5.md','压力对照':'H5.md','动作上限':'information.md',
    'C6':'C6.md','U5':'U5.md','J4':'J4.md','B4':'B4.md','A5':'A5.md','D6':'D6.md','G4':'G4.md','L4':'L4.md',
    '交互报告':'report-zh.html','英文工作稿':'iros/paper.pdf'}
LINKS={'起点':GH+'/tree/5e5da1f20dc30a0cd25c5c7e1f2f4a764ffee018',
    '原生硬地':RES+'062-velocity/README.md','早期试验':RES+'round-20261226/README.md','W2 与 W3':RES+'contact-20261226/walk.md',
    '逐父配对':RES+'contact-20261226/w2-paired.csv','外部接触':RES+'contact-20261226/README.md','分卷核验':RES+'contact-20261226/receipts/w2.json',
    '日志':REF+'docs/S1_DAILY_WORKLOG.md','运行约定':REF+'AGENTS.md','初代视频':GH+'/releases/tag/tm01-r1-evidence-20261022',
    'W2 回放':GH+'/releases/tag/p14-walk-view-20261227','Go2 数据':'https://doi.org/10.5281/zenodo.19336009',
    '当前批次':RES+'motion-20261227/README.md','项目状态':REF+'docs/CURRENT_STATE.md'}
for title,path in NAV.items():
    LINKS[title]=DOC+path if not path.startswith('../')else REF+'docs/research/'+path[3:]
for title,path in {'旧回放':'history/README.md','步态审查':'gait/README.md','终止分解':'d4/README.md','第一条路径':'k5/engineering.csv',
     '传感时钟':'sensing/README.md','力估计':'e4/README.md','逐程序结果':'u5/early/trajectories.csv','筛选反例':'u5/early/README.md',
     '再执行':'u5/early/c6-implementation-check.csv','反事实对照':'u5/early/alternative-menus.csv','回收清单':'history/w63-video-locations.csv',
     '视频覆盖':'history/video-coverage.csv','前 12 秒':'k5/first-12s.csv'}.items():
    LINKS[title]=RES+'motion-20261227/'+path


def rows(path):
    with path.open(encoding='utf8',newline='')as f:return list(csv.DictReader(f))


INK='#183941';GREEN='#08786c';RUST='#b24b2b';PURPLE='#75638b';MUTED='#536d71';GRAY='#cbd9d6'


class Plot:
    def __init__(self,h):
        self.s=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 678 {h}">']
    def text(self,x,y,t,size=13,color=INK,anchor='start',weight=400):
        self.s.append(f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{html.escape(t)}</text>')
    def rect(self,x,y,w,h,fill):
        self.s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')
    def line(self,x,y,a,b,color=GRAY,width=1,dash=False):
        rule='5 4' if dash else 'none'
        self.s.append(f'<path d="M{x:.2f},{y:.2f} L{a:.2f},{b:.2f}" fill="none" stroke="{color}" stroke-width="{width}" stroke-dasharray="{rule}"/>')
    def dot(self,x,y,color,r):
        self.s.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" fill="{color}" r="{r}"/>')
    def poly(self,points,color,width=2.25):
        s=' '.join(f'{x:.2f},{y:.2f}'for x,y in points)
        self.s.append(f'<polyline stroke="{color}" fill="none" stroke-width="{width}" stroke-linejoin="round" points="{s}"/>')
    def html(self):return ''.join(self.s)+'</svg>'


def guard():
    g=read(OUT/'u5/early/guard.json')
    q=Plot(299)
    r=g['paths'][0];t=r['decision'];end=r['first_lift']
    data=np.asarray(r['actual'])
    check(t==1821 and end==1835 and np.max(data[t-g['start'],[1,2]])==0,'witness')
    q.text(18,29,'原程序的接替对角载荷',16,INK,weight=700)
    q.text(656,28,'14928  /  0.9 m/s  /  低牵引转向',13,MUTED,'end')
    indices=np.arange(t-8,end+7)
    x=lambda v:55+598*(v-indices[0])/(len(indices)-1)
    high=math.ceil(np.max(data[indices-g['start'],1:3])/40.)*40
    y=lambda v:228-v*135/high
    q.rect(x(t),75,x(end)-x(t),153,'#e0eeea')
    for v in np.linspace(0,high,5):
        q.line(55,y(v),653,y(v))
        q.text(45,y(v)+4,str(int(v)),12,MUTED,'end')
    q.text(17,70,'N',13,MUTED)
    for j in [t-8,t,t+7,end,end+6]:
        q.text(x(j),248,'%.3f'%(j*.002),12,MUTED,'middle')
    for r0,c,lab in [(t,RUST,'选择后续程序'),(end,GREEN,'实际撤脚')]:
        q.line(x(r0),66,x(r0),229,c,1.2,True)
        q.text(x(r0),58,lab,14,c,'middle',600)
    q.text((x(t)+x(end))/2,87,'等待 28 ms',14,GREEN,'middle',700)
    for f,c in [(1,GREEN),(2,PURPLE)]:
        pts=[(x(j),y(data[j-g['start'],f]))for j in indices]
        q.poly(pts,c)
        for a,b in pts:q.dot(a,b,c,2.45)
    q.line(22,277,48,277,GREEN,3);q.text(55,282,'右前脚',13,GREEN)
    q.line(148,277,174,277,PURPLE,3);q.text(181,282,'左后脚',13,PURPLE)
    q.text(650,282,'物理时间 / 秒     每个点间隔 2 ms',13,MUTED,'end')
    return q.html()


def speeds():
    data=rows(OLDER/'w2-paired.csv')
    data={r['group']:r for r in data if r['metric']=='qualified'and r['variant']=='period'and r['reference']=='both'}
    q=Plot(253)
    q.text(14,27,'时序改变后的严格通过率差值',16,weight=700)
    q.text(660,27,'百分点 · 按入场状态配对',13,MUTED,'end')
    x=lambda v:141+v*29.5
    for t in (-2,0,4,8,12):
        q.line(x(t),47,x(t),219,MUTED if t==0 else GRAY,1.15 if t==0 else .9,True)
        q.text(x(t),238,str(t),12,MUTED,'middle')
    for j,label in enumerate(['0.3','0.5','0.7','0.9','总体']):
        row=data['speed='+label if j<4 else 'assigned']
        a,b,c=[float(row[k])*100 for k in ('lower','difference','upper')]
        y=64+35*j
        tone=GREEN if j>=3 else '#75878b'
        q.text(15,y+5,label,14,INK,weight=600)
        q.line(x(a),y,x(c),y,tone,2.5)
        for k in [a,c]:q.line(x(k),y-5,x(k),y+5,tone,2)
        q.dot(x(b),y,tone,5)
        q.text(660,y+4,f'{b:+.2f}  [{a:.2f}, {c:.2f}]'.replace('-','−'),13,tone,'end',600)
    return q.html()


def drift():
    d=rows(OUT/'k5/first-12s.csv')
    q=Plot(286);q.text(16,26,'L1 记录前 12 秒 · 估计竖直速度',16,weight=700)
    q.text(656,26,'m/s     每 100 ms 取末值',13,MUTED,'end')
    x=lambda t:48+599*t/12
    y=lambda v:202-v*8.2
    for unit in [0,5,10,15]:
        q.line(x(0),y(unit),x(12),y(unit))
        q.text(37,y(unit)+4,str(unit),12,MUTED,'end')
    for unit in range(0,13,2):q.text(x(unit),226,str(unit),12,MUTED,'middle')
    trim=[('right',MUTED),('force_only',GREEN),('balance',RUST)]
    for k,c in trim:
        seq=[r for r in d if r['method']==k]
        check(len(seq)==120,'series')
        pts=[(x(float(r['t1_s'])),y(float(r['vz_end'])))for r in seq]
        q.poly(pts,c,2.8 if k!='right'else 1.4)
    q.line(x(4.036),49,x(4.036),205,RUST,1,True)
    q.text(x(4.036)+9,67,'4.036 s 首次超过 1 m/s',13,RUST,weight=700)
    q.line(18,260,45,260,RUST,3);q.text(53,265,'力与积分都修正',13,RUST)
    q.line(221,260,248,260,GREEN,3);q.text(256,265,'只修正力，与原始端点近乎重合',13,GREEN)
    q.text(650,265,'时间 / 秒',13,MUTED,'end')
    return q.html()


def snapshot():
    contact_status.REVS.update(SOURCES)
    data=[contact_status.status(k)for k in SOURCES]
    for k,v in zip(SOURCES,data):
        check(v['source']==SOURCES[k]and sum(v['counts'].values())==v['total'],'status')
    n=sum(q['total']for q in data);positions=sum(q['positions']for q in data)
    check(n==3127 and positions==84676,'registered')
    return data


def board(data):
    names=['节律与延迟','终止复演','观测拟合','同父动作树','校正与策略','压痕几何','地面网格','在线交付','闭环估计',
           '跨足历史','伺服前馈','双支撑力矩','残差限幅','端点动量','试探观测','有载滑移','联合控制','实机回放','力矩偏差','等待与恢复']
    assert len(names)==len(data)
    head=['批次','研究内容','结算任务 / 登记','物理数','已发布','状态']
    out=['<table class="narrow"><tr>'+''.join('<th>'+t+'</th>' for t in head)+'</tr>']
    for name,r in zip(names,data):
        label=r['lane'].removeprefix('P14');c=r['counts']
        verified=(OUT/'receipts'/(label.lower()+'.json')).is_file()
        state='已复核'if verified else '需排查' if r['issues']or r['holds']else '已签收'if r['phase']=='complete'else '上传重试'if r['upload_issues']else '待资源或上游'if not c.get('running',0) and not c.get('done',0)else'推进中'
        qty=f"{c.get('done',0):,} / {r['total']:,}"
        if c.get('not_selected'):qty+=f"（跳过 {c['not_selected']}）"
        out.append('<tr>'+''.join(f'<td>{s}</td>'for s in
          [f'<a href="{GH}/commit/{r["source"]}">{label}</a>',name,qty,f"{r['physical']:,}",str(r['registered_release_jobs']),state])+'</tr>')
    return ''.join(out)+'</table>'


def assemble():
    root=ROOT/'scripts/p14';css=(root/'review-zh.css').read_text()
    raw=(root/'review-zh.template.html').read_text()
    data=snapshot()
    t=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d  %H:%M')
    tags={'guard':guard(),'speeds':speeds(),'drift':drift(),'w63':(OUT/'history/w63-returns.svg').read_text(),
      'board':board(data),'asof':t,'estimated':f"{sum(r['physical']for r in data):,}",
      'done':f"{sum(r['counts'].get('done',0)for r in data):,}",
      'release':f"{sum(r['registered_release_jobs']for r in data):,}",
      'skip':f"{sum(r['counts'].get('not_selected',0)for r in data):,}"}
    for k,v in tags.items():raw=raw.replace('{{'+k+'}}',v)
    check('{{'not in raw,'unresolved marker')
    pages=raw.strip().split('<!-- page -->')
    result=[]
    for j,a in enumerate(pages,1):
        label,nav,content=a.strip().split('\n',2)
        urls='　·　'.join(f'<a href="{LINKS[key]}">{key}</a>'for key in nav.split('|'))
        item=(f'<section id="p{j}" class="{"intro" if j==1 else "body"}">'
              f'<header><strong>MCP-RL　/　Go2</strong><span>P14　06.2　｜　{label}</span></header>'
              f'<main>{content.strip()}</main><p class="source">资料　{urls}</p>'
              f'<footer><span>研究复核　·　仿真开发与外部日志　　{t}　北京</span><b>{j:02d}　/　{len(pages):02d}</b></footer></section>')
        result.append(item)
    h='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>未知地面上的连续换支 · MCP-RL 研究审查</title><style>'+css+'</style><body>'+''.join(result)+'</body></html>'
    d=ROOT/'work/study28';d.mkdir(parents=True,exist_ok=True)
    (d/'review-zh.html').write_text(h)
    put(d/'brief-state.json',dict(at=t,lanes=data))
    print('pages',len(result),'characters',len(h),'snapshot',t,*(tags[k]for k in ('done','release','estimated')))


if __name__=='__main__':assemble()
