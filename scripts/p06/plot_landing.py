"""Replot the fixed impact audit. Only uses the checked-in numerical summaries."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
import numpy as np
p=Path(__file__).resolve().parents[2]/'results/terrain_memory/p06/landing'
read=lambda s:list(csv.DictReader((p/(s+'.csv')).open(encoding='utf8')))
rows=read('rows');segments=read('segments')
d={r['arm']:r for r in rows if r['parent']=='49'and r['card']=='hidden_hold'}
s={(r['arm'],r['from_ms']):r for r in segments if r['parent']=='49'and r['card']=='hidden_hold'}
font=next(k for k in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC']if k in {x.name for x in font_manager.fontManager.ttflist})
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':11,'text.color':'#19383c'})
fig=plt.figure(figsize=(12.8,6.2),facecolor='#f6f8f7')
fig.text(.05,.92,'49 号长停　两种减速一起用，代价集中在恢复后段',fontsize=19,weight='bold')
fig.text(.05,.853,'同一初始状态，放行后观察 4 秒。四组都走完，峰值、滑移与机械功的变化方向不同。',fontsize=12,color='#4a6166')
colors=['#638296','#077964','#5665ae','#c45432'];labels=['原控制','仅竖向','仅切向','联合']
acts=['base','normal','tangent','combined']
def tidy(ax):
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6,colors='#435c62')
    ax.set_axisbelow(True);ax.grid(axis='y',lw=.7,color='#d9e3e4')
for j,(key,title,cap) in enumerate([('worst_4ms_avg_N','最坏 4 ms 均值峰（N）',500),('recorded_slip_mm','全程滑移（mm）',125)]):
    l=[.05,.35][j]
    fig.text(l,.738,title,weight='bold',fontsize=13)
    ax=fig.add_axes([l+.028,.258,.235,.43])
    tidy(ax)
    vals=[float(d[a][key]) for a in acts]
    ax.set_ylim(0,cap);ax.set_yticks([0,cap*.4,cap*.8]);ax.set_xticks(range(4),labels,fontsize=10)
    ax.bar(range(4),vals,color=colors,width=.64)
    for i,y in enumerate(vals):ax.text(i,y+.026*cap,f'{y:.1f}',ha='center',color=colors[i],fontsize=10)
ax=fig.add_axes([.68,.258,.276,.43]);tidy(ax)
fig.text(.65,.738,'联合减速相对原控制多做的功（J）',weight='bold',fontsize=13)
keys=['0','1500','2500','3500']
vals=[float(s['combined',k]['work_J'])-float(s['base',k]['work_J'])for k in keys]
ax.axhline(0,color='#44656e',lw=1)
ax.set_ylim(-10,35);ax.set_yticks([-5,0,10,20,30]);ax.set_xticks(range(4),['0–1.5','1.5–2.5','2.5–3.5','3.5–4'],fontsize=10)
ax.bar(range(4),vals,color=['#638296','#077964','#c45432','#c45432'],width=.65)
for i,v in enumerate(vals):ax.text(i,v+(1.2 if v>=0 else -3.4),f'{v:+.2f}',ha='center',fontsize=10)
ax.set_xlabel('放行后的时间（s）',labelpad=7)
fig.text(.05,.115,'最后半秒多做 27.61 J，约占全程新增机械功的 82%。按前进距离归一化后，单位距离机械功也从 116.85 升至 140.93 J/m。',fontsize=11)
fig.text(.05,.053,'来源为 5 kHz 原生仿真记录。机械功按各关节功率绝对值积分，不能直接当作电池耗电量。单一起点的差异仍需独立复验。',fontsize=10,color='#536a70')
fig.savefig(p/'49-late.png',dpi=115)
