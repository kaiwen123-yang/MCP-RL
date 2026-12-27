"""Plot an explicitly selected terminal discrepancy, sampled from recorded motion only."""
from pathlib import Path
import numpy as np,csv
from .motion_export import OUT
from .common import BASE,sha,check
from .w63_video_history import check_trace
import argparse


def draw(root):
    parent='p2-ac-m630804-s63092-B'
    with (OUT/'history/w63-p2-paths.csv').open(encoding='utf8')as f:rows=list(csv.DictReader(f))
    docs={a['arm']:a for a in rows if a['parent']==parent}
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="528" viewBox="0 0 1040 528" role="img">',
     '<title>W63 旧任务 · 固定程序与 MPPI 的返回轨迹</title><desc>相同出发的位置，固定程序返回出发处，两次 MPPI 的横坐标仍约为 1.1 米。</desc>',
     '<rect width="1040" height="528" fill="#faf9f5"/>',
     '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#153038">']
    def text(x,y,msg,size=15,weight=400,color='#153038',anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{color}">{msg}</text>')
    text(48,47,'W63 · 走完 24 秒，仍可能没回到起点',26,700)
    text(48,77,'630804 号材料   /   63092 号种子   /   B 路线   /   四臂同一物理前序',15,400,'#4c6366')
    def px(x):return 89+x*30.4
    def py(y):return 428-(y-.35)*157
    def rule(a,b,c,d,color,dash=''):
        svg.append(f'<line x1="{a}" y1="{b}" x2="{c}" y2="{d}" stroke="{color}" stroke-dasharray="{dash or "none"}"/>')
    text(50,120,'x / m',16,600)
    for k in [.5,1.,1.5,2.]:
        rule(89,py(k),px(24),py(k),'#d8dfda');text(73,py(k)+5,'%.1f'%k,14,400,'#466462','end')
    for k in [0,4,8,12,16,20,24]:
        rule(px(k),145,px(k),428,'#e9ede9')
        text(px(k),449,str(k),14,400,'#466462','middle')
    text(px(24)+43,449,'查询时间 / s',14)
    rule(89,py(.6032355),px(24),py(.6032355),'#41595a','3,4')
    for key,name,c,end in [('A1C1','MPPI · 保持上次','#9f5271',356),('A0C1','MPPI · PANN','#bb5b10',301),
                              ('A0C0','固定 · 两种模型','#067966',415)]:
        row=docs[key];v=check_trace(root/parent/key/'trajectory.npz',row['trajectory_sha256'])
        if key=='A0C0':check(docs['A1C0']['movement_sha256']==row['movement_sha256'],'fixed pair')
        ix=np.unique(np.r_[0:len(v):16,len(v)-1]);x=px(v[ix,0]-v[0,0]);y=py(v[ix,1])
        s=' '.join('%.2f,%.2f'%(a,b)for a,b in zip(x,y))
        svg.append(f'<polyline points="{s}" stroke="{c}" stroke-width="2.4" fill="none"/>')
        rule(x[-1],y[-1],850,end-7,c)
        svg.append(f'<circle cx="{x[-1]}" cy="{y[-1]}" r="4" fill="{c}"/>')
        text(863,end-9,name,15,600,c);text(863,end+12,'回程误差 %.3f m'%float(row['home_error_m']),14,400,c)
    text(48,497,'位置来自 500 Hz 保存状态。曲线共用查询起点，虚线是起始横坐标。右侧误差为二维回程误差。',15,400,'#526569')
    svg.append('</g></svg>')
    (OUT/'history/w63-returns.svg').write_text('\n'.join(svg)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--jobs',type=Path,default=BASE/'MCP-RL-w63/work/w63/jobs')
    draw(p.parse_args().jobs)
