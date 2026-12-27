"""Build the Chinese review from signed evidence and an explicitly dated live snapshot."""
from .common import *
from .motion_export import OUT,SOURCES
import json,csv,html,math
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


for name in ['U6','T5','K6','K7','B5','H7','K8']:
    LINKS[name]=DOC+name+'.md'
LINKS.update({'联合复算':DOC+'joint-audit.md','交接':DOC+'handoff.md','排序证明':DOC+'ranking.md','八起点实发':RES+'motion-20261227/c6/margins-8.csv',
    '训练间距':RES+'motion-20261227/u5/early/margins.csv','漂移下界':DOC+'basin.md','英文补充':DOC+'iros/supplement.pdf',
    '五组视频':GH+'/releases/tag/p14-u5-view-20261227',
    '原件恢复':DOC+'storage/README.md','重算脚本':REF+'scripts/p14/study_audit.py'})
for name,path in {'J4 分组':'j4/train-32/observations.csv','U5 分组':'u5/train-32/observations.csv',
    '足迹证据':'t4/README.md','菜单比较':'u5/train-32/menu_summary.csv','效用分解':'u5/train-32/decomposition.csv',
    '六条分叉':'u5/train-32/14944.csv','失载时刻':'u5/train-32/missing_load.csv',
    '恢复对照':'k8/README.md','恢复原表':'k8/recovery-check.csv','预计完工':'audit/completion.md','任务快照':'audit/lanes.csv','签收复核':'audit/published.csv','复核范围':'audit/published.json',
    '四组开头试验':'opening/README.md','时序表':'opening/counts.csv','因子分解':'opening/factors.csv',
    '完整估计':'e4/comparison.csv','种子配对':'e4/crossed.csv','全部记录':'k6/README.md',
    '逐窗数据':'k6/windows.csv','实机时钟':'k6/timing.csv','原递推界':'k6/basin.csv',
    '早期菜单':'u5/early/first16-menus.csv','视频及原始记录':'u5/early/published-traces.csv'}.items():
    LINKS[name]=RES+'motion-20261227/'+path


def queue_plot():
    values={(r['program'],r['clock']):int(r['strict']) for r in rows(OUT/'opening/counts.csv')
            if r['lane']=='w4'and r['split']=='speed=0.9'and r['n']=='72'}
    check(len(values)==12,'W4 prefix')
    q=Plot(263)
    q.text(18,25,'同一起点，0.9 m/s 的指令施加时刻',16,INK,weight=700)
    q.text(654,25,'每组 72 条，线的两端为严格通过数',12,MUTED,'end')
    q.text(18,54,'摆期 / 重叠 ms',13,MUTED)
    q.dot(424,50,RUST,4.2);q.text(436,54,'多等 2 ms',13,RUST,weight=700)
    q.dot(560,50,GREEN,4.2);q.text(572,54,'即时执行',13,GREEN,weight=700)
    at=lambda x:126+7.10*x
    for x in [0,12,24,36,48,60,72]:
        q.line(at(x),71,at(x),228)
        q.text(at(x),248,str(x),13,MUTED,'middle')
    for j,(k,label)in enumerate([('short','152 / 24'),('swing','200 / 24'),('overlap','152 / 50'),
                                 ('middle','176 / 38'),('period','200 / 50')]):
        y=84+33*j;a=values[k,'fifo'];b=values[k,'clean']
        q.text(18,y+4,label,14,INK,'start',700 if j==4 else 500)
        q.line(at(a),y,at(b),y,'#91aea8',2.2)
        for v,dx,c,anchor in [(a,-10,RUST,'end'),(b,10,GREEN,'start')]:
            q.dot(at(v),y,c,5);q.text(at(v)+dx,y+4,str(v),14,c,anchor,700)
    return q.html()


def drift8():
    z=[r for r in rows(OUT/'k6/windows.csv') if r['trial']=='8'and r['ticks']=='100']
    check(len(z)==1374,'L8')
    q=Plot(263)
    q.text(18,25,'L8　仅调力估计，也会改变后续速度',16,INK,weight=700)
    q.text(656,25,'0.2 s 窗口　/　水平净位移折算速度 m/s',12,MUTED,'end')
    x=lambda a:48+1.66*a
    y=lambda b:193.-31.*b
    for t in range(5):
        q.line(47,y(t),639,y(t));q.text(36,y(t)+4,str(t),12,MUTED,'end')
    for t in range(0,351,50):q.text(x(t),214,str(t),12,MUTED,'middle')
    q.line(x(218.408),54,x(218.408),193,RUST,1.1,True)
    q.text(x(218.408)-10,55,'218.408 s　估计竖直速率首次超 1 m/s',13,RUST,'end',600)
    for key,c,th in [('force_only',RUST,2.3),('right',GREEN,2.5),('marker_mps',INK,1.25)]:
        pts=' '.join(f'M{x(.002*float(r["start_tick"])+.1):.2f} {y(float(r[key])):.2f}h.2'for r in z)
        q.s.append(f'<path d="{pts}" fill="none" stroke="{c}" stroke-linecap="round" stroke-width="{th}"/>')
    for a,name,c in [(21,'光学动捕',INK),(155,'原端点',GREEN),(280,'只修正力',RUST)]:
        q.line(a,239,a+22,239,c,2.8);q.text(a+28,244,name,13,c)
    q.text(650,244,'原记录时间 / 秒',13,MUTED,'end')
    return q.html()


def seed_plot():
    data=rows(OUT/'e4/crossed.csv')
    q=Plot(228)
    q.text(18,25,'加入未来监督后，法向力 RMSE 变化',16,INK,weight=700)
    q.text(654,25,'单位 N　/　负值为改善',13,MUTED,'end')
    x=lambda a:392+a*590
    for i in [-.4,-.3,-.2,-.1,0,.1,.2,.3,.4]:
        q.line(x(i),49,x(i),173,MUTED if i==0 else GRAY,dash=i==0)
        q.text(x(i),190,f'{i:g}',12,MUTED,'middle')
    for j,k in enumerate(['no_veto','archive']):
        v=next(r for r in data if r['controller']==k and r['reference']=='history'and r['metric']=='load_pred')
        y=70+j*66
        q.text(18,y+4,'原 S3' if j else '无网络否决',14,INK,weight=700)
        q.text(18,y+25,'均值 '+format(float(v['mean']),'+.4f'),13,MUTED)
        for a,c,w in [('crossed','#99b3b9',5.),('parent',INK,8.)]:
            q.line(x(float(v[a+'_low'])),y,x(float(v[a+'_high'])),y,c,w)
        for p in json.loads(v['seed_means']):q.dot(x(p),y+18,GREEN if p<0 else RUST,4.4)
    q.text(18,216,'宽度较长的浅线　父与种子交叉重抽　　　　深线　固定训练种子重抽父　　　　点　单次训练',12.8,MUTED)
    return q.html()


def footprints():
    from . import t5
    q=Plot(230)
    q.text(15,23,'两次圆盘投影相距 24 mm',14,INK,weight=700)
    q.text(346,23,'两点相距 44 mm，网格为 120 mm',14,INK,weight=700)
    q.line(318,11,318,220,GRAY)
    for x,c in [(122,GREEN),(189,RUST)]:
        q.s.append(f'<circle cx="{x}" cy="112" r="61.4" fill="{c}" fill-opacity=".17" stroke="{c}" stroke-width="1.8"/>')
        q.dot(x,112,c,3.4)
    q.line(122,112,189,112,INK,1.2,True)
    q.text(155,101,'24',13,INK,'middle',600)
    q.text(155,209,'交叠面积约占一个盘的 '+format(t5.disk(.024)*100,'.1f')+'%',13,GREEN,'middle',700)
    for i,a in enumerate([367,525]):
        q.rect(a,54,118,118,'#e7efeb')
        for j in range(3):
            q.line(a+59*j,54,a+59*j,172,'#aec5bf')
            q.line(a,54+59*j,a+118,54+59*j,'#aec5bf')
        xx=a+(18 if i==0 else 48)
        for j,c in enumerate([GREEN,RUST]):
            q.dot(xx+j*59*44/120.,93,c,4.4)
        q.text(a+59,155,('同格','分格')[i],13,INK,'middle',600)
    q.text(505,209,'随机位置与方向的同格率约 '+format(t5.random_grid(.044,.12)*100,'.1f')+'%',13,GREEN,'middle',700)
    return q.html()

def joint_flow():
    q=Plot(225)
    blocks=[(14,145,'可见历史',['−16 和 −2 ms','速度、目标脚号']),
            (180,148,'A　先选试探',['自然或主动加载','再取 2 和 6 ms 包']),
            (349,147,'B　排后续动作',['六个程序的后果','下一至四次换支']),
            (518,145,'C　执行与回传',['接替、备用和行程','先获准，再撤脚'])]
    for i,(a,w,name,body) in enumerate(blocks):
        q.rect(a,22,w,96,'#dceee8' if i!=3 else '#f4e4da')
        q.text(a+12,46,name,14,GREEN if i!=3 else RUST,weight=700)
        for j,t in enumerate(body):q.text(a+12,74+22*j,t,12.5,INK)
        if i<3:
            q.line(a+w+2,69,a+w+16,69,MUTED,1.5)
            for sign in (-1,1):q.line(a+w+16,69,a+w+10,69+sign*5,MUTED,1.5)
    q.s.append('<path d="M591,119 L591,144 L251,144 L251,120 M246,128 L251,120 L256,128 M422,144 L422,120 M417,128 L422,120 L427,128" fill="none" stroke="'+RUST+'" stroke-width="1.7"/>')
    q.text(416,165,'训练时，用带执行约束的后续价值更新前后两次选择',13.5,RUST,'middle',700)
    q.text(338,201,'原始仿真分叉只提供训练和核对用的标签，实发时只持有当前路径的可见输入。',13,MUTED,'middle')
    return q.html()


FAMILIES={
 'w4':'摆期、重叠与命令等待','d4':'终止位置重放','e4':'状态估计拟合','d5':'下腿与局部压痕',
 'w5':'长路线地面范围','e5':'估计输出实际写入','e6':'力估计软件限幅','l4':'一拍延迟前馈',
 'g4':'支撑轴力矩投影','h4':'单包与动量校正','h5':'力矩标度偏差',
 'k5':'外部 Go2 九条记录','k6':'第七条与分时域汇总','k7':'脚间一致性与纠正',
 'j4':'同父物理动作树','b4':'后果校正和事件策略','z5':'新起点在线实发','a5':'相同目标下的观测价值',
 'd6':'足底冲量和有载滑移','u5':'单包联合控制','c6':'等待与恢复许可','u6':'一拍延迟联合执行',
 'b5':'带执行约束的联合训练','t4':'跨足沉降历史','t5':'格长与单元原点','h7':'估计纠正的实发影响','k8':'已漂移状态的重新纠正'}


def snapshot():
    s=read(OUT/'audit/summary.json')
    d={r['lane']:r for r in rows(OUT/'audit/lanes.csv')}
    check(set(d)==set(SOURCES)==set(FAMILIES),'registration')
    for name,q in d.items():
        check(q['source']==SOURCES[name],'source')
    for key in ['jobs','physical','success','published','registered_positions','skipped','error','blocked']:
        check(sum(int(row[key])for row in d.values())==s['totals'][key],'totals')
    return s,d


def board(data,start,stop):
    head=['批次','任务类型','算完 / 登记','仿真数','已发布','状态']
    out=['<table class="compact jobs"><tr>'+''.join('<th>'+t+'</th>' for t in head)+'</tr>']
    for label in list(FAMILIES)[start:stop]:
        r=data[label]
        verified=r['remote_checked']=='True'
        if int(r['error']) or int(r['blocked']):status='原错误保留' if label=='k5'else '需复查'
        elif verified:status='已核验'
        elif r['phase']=='complete':status='已签收'
        elif int(r['upload_alerts']):status='上传重试'
        elif r['phase']=='await_publication':status='等待发布'
        elif int(r['running']):status='运行中'
        elif int(r['queued']):status='等待资源'
        elif int(r['success']):status='接续中'
        else:status='待上游或资源'
        count=f"{r['success']} / {r['jobs']}"
        if int(r['skipped']):count+='  ◇'+r['skipped']
        out.append('<tr>'+''.join(f'<td>{h}</td>'for h in
          [f'<a href="{GH}/commit/{r["source"]}">{label.upper()}</a>',FAMILIES[label],count,
           f"{int(r['physical']):,}",str(r['published']),status])+'</tr>')
    return ''.join(out)+'</table>'


def navigation(raw):
    pages=[p.strip().splitlines()[0]for p in raw.split('<!-- page -->')]
    items=[('三项研究问题','三项创新的准确含义'),('历史路径','从最早期到 P14 的反例'),
          ('P14 阶段对账','06.2 原计划逐项核对'),('执行延迟与步态','多等一拍的步态代价'),
          ('估计与种子','三个训练种子的波动'),('实机记录上的反例','为什么只改力也会漂移'),
          ('训练路径反例','误删可行程序的实发证据'),('联合训练','两次选择共用执行约束'),
          ('实际执行与负载窗口','力矩真正变化的时刻'),('长期材料记忆','跨足记忆与网格原点'),
          ('论文与下一阶段','IROS 主线和正式检验'),('D57 运行与来源','批次、回执和执行版本')]
    labels=[]
    for name,caption in items:
        page=pages.index(name)+1
        labels.append(f'<a href="#p{page}"><span>{page:02d}</span><b>{caption}</b></a>')
    return ''.join(labels)

def eta_page():
    t=read(OUT/'audit/completion.json')
    def time_tag(s):return s[5:16].replace('-','/').replace('T',' ')
    body=['<table class="compact nums"><tr><th>J4 / U5</th><th>计算</th><th>加上载滞后</th><th>慢速计算</th><th>余量 GiB</th></tr>']
    for k,case in t['cases'].items():
        state=' / '.join('开'if s=='1'else '关' for s in (k[1],k[3]))
        b=case['base']
        row=[state,time_tag(b['compute_end']),time_tag(b['plus_tail']),time_tag(case['slow']['compute_end']),
             f"{b['headroom_gib']:+.1f}"]
        body.append('<tr>'+''.join('<td>'+s+'</td>'for s in row)+'</tr>')
    return {'eta_table':''.join(body)+'</table>', 'eta_free':f"{t['free_gib']:.1f}", 'eta_stamp':time_tag(t['snapshot'])}


def assemble():
    root=ROOT/'scripts/p14';css=(root/'review-zh.css').read_text()
    raw=(root/'review-zh.template.html').read_text()
    s,data=snapshot();c=s['totals']
    t=s['ended'][:16].replace('T',' ')
    proof=read(OUT/'audit/published.json')
    tags={'navigation':navigation(raw),'guard':guard(),'speeds':speeds(),'drift':drift(),'w63':(OUT/'history/w63-returns.svg').read_text(),
      'board1':board(data,0,14),'board2':board(data,14,None),'asof':t,'queue':queue_plot(),
      'seeds':seed_plot(),'drift8':drift8(),'procedure':joint_flow(),'footprints':footprints(),
      'peak':str(s['workers']['peak_lower_bound']),'six':str(s['workers']['at_least_six_s']//60),
      'sessions':str(s['controllers_expected']),'total_lanes':str(len(data)),'checked':str(len(s['full_release_audits'])),
      'signed_n':f"{proof['jobs']:,}",'signed_m':f"{proof['members']:,}",
      'signed_gb':format(proof['bytes']/1.e9,'.2f'),'signed_at':proof['end'][:16].replace('T',' ')}
    tags.update(eta_page())
    for field in c:tags[field]=format(c[field],',')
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
    print('pages',len(result),'characters',len(h),'snapshot',t,*(tags[k]for k in ('success','published','physical')))


if __name__=='__main__':assemble()
