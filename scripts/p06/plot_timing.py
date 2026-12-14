"""Visual summary of independent seeds and communication delay readouts."""
from pathlib import Path
import csv,statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for file in ('C:/Windows/Fonts/msyh.ttc','C:/Windows/Fonts/msyhbd.ttc'):
    if Path(file).exists():fm.fontManager.addfont(file)
navy='#132f42';blue='#21719b';jade='#037968';rust='#bc4e31';ink='#446073'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans'],
    'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'axes.unicode_minus':False,'text.color':navy,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'figure.facecolor':'white'})
path=Path(__file__).resolve().parents[2]/'results/terrain_memory/p06'
def read(f):
    with f.open(encoding='utf-8-sig')as stream:return list(csv.DictReader(stream))
fig=plt.figure(figsize=(13.5,6.25))
fig.text(.045,.906,'两项容易被平均分掩盖的结果',fontsize=22,weight='bold')
fig.text(.045,.834,'左图比较同配方下的六次独立训练，右图只改变旧轨迹上读数到达的时间和确认规则。',color=ink)
fig.text(.045,.746,'A   辅助预测足力的六次训练',fontsize=15,weight='bold')
fig.text(.528,.746,'B   信号变旧后，应该多等几拍吗？',fontsize=15,weight='bold')
g=sorted([r for r in read(path/'night/gait.csv')if r['arm']=='predict' and r['panel']=='now'],key=lambda r:r['seed'])
assert len(g)==6
a=fig.add_axes([.084,.265,.36,.405])
v=np.arange(len(g))
for i,r in enumerate(g):
    n=int(r['exchange_joint'])
    a.bar(i,n,width=.68,color=jade if n else '#cedde5',zorder=2)
    a.text(i,n+6,str(n),ha='center',fontsize=13,color=jade if n else rust,weight='bold')
    a.text(i,-62,'%.1f%%'%(100*float(r['control25_share'])),ha='center',fontsize=11,color=rust if int(r['exchange_joint'])==0 else jade)
a.set_ylim(0,360);a.set_yticks([0,80,160,240,320]);a.set_ylabel('严格通过数  /  320')
a.set_xticks(v,[r['seed'] for r in g]);a.set_xlim(-.6,5.6)
a.grid(axis='y',color='#dae5e9');a.tick_params(length=0,pad=6)
fig.text(.045,.117,'种子编号下标注的是 25 Hz 在关节目标变化中的能量占比。',fontsize=10.8,color=ink)
fig.text(.045,.062,'四个零分模型都存在高幅度的两拍往复，需要单独查因。',fontsize=10.8,color=ink)
ax=fig.add_axes([.567,.265,.386,.405])
records=read(path/'delay.csv');cases=read(path/'force.csv')
ages=[0,2,6,10,12,18,20]
for h,rule,col,style in [('固定等四拍','persist6',blue,'o-'),('按读数年龄缩短等待','adaptive',rust,'s--')]:
    vals=[]
    for n in ages:
        if n in [0,12]:
            domain='clean'if n==0 else 'lag6'
            values=[int(r['verified'])for r in cases if r['id'].startswith('S6-cross-joint-')and r['rule']==rule and r['domain']==domain]
        else:
            values=[int(r['verified'])for r in records if r['positive']=='560' and r['model']=='joint'and r['rule']==rule and int(r['extra_ms'])==n]
        assert len(values)==3
        vals.append(statistics.mean(values))
    ax.plot(ages,vals,style,color=col,lw=2.2,ms=6,label=h,zorder=3)
    for i in (4,6):
        ax.annotate(f'{vals[i]:.0f}',(ages[i],vals[i]),xytext=(0,9 if vals[i]>450 else -18),textcoords='offset points',ha='center',color=col,fontsize=11,weight='bold')
ax.set_ylim(0,580);ax.set_xticks(ages);ax.set_xlim(-.6,20.8);ax.set_ylabel('正确确认数  /  560');ax.set_xlabel('额外延迟  /  ms')
ax.grid(axis='y',color='#dae5e9');ax.tick_params(length=0,pad=6);ax.legend(loc='lower left',frameon=False,ncol=2,fontsize=10)
fig.text(.528,.117,'模型使用时间信息和解析融合。同一组 560 个承重事件，三种子平均。',fontsize=10.8,color=ink)
fig.text(.528,.062,'只显示实测延迟点，连线便于阅读。判断正确不等于机器人任务通过。',fontsize=10.8,color=ink)
fig.savefig(path/'night/timing.png',dpi=120)
plt.close(fig)
