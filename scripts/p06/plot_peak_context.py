"""Two distinct force windows, paired under fixed timing. Source is peak_context.py."""
import csv,statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
dest=Path(__file__).resolve().parents[2]/'results/terrain_memory/p06/night'
def read(name):
    with (dest/name).open(encoding='utf8')as stream:return list(csv.DictReader(stream))
for file in ['C:/Windows/Fonts/msyh.ttc','C:/Windows/Fonts/msyhbd.ttc']:
    if Path(file).exists():fm.fontManager.addfont(file)
navy='#132f42';blue='#21719b';jade='#037968';orange='#bf523d';ink='#446073'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans'],
    'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'axes.unicode_minus':False,'text.color':navy,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'figure.facecolor':'white'})
fig=plt.figure(figsize=(12.5,7.25))
fig.text(.046,.925,'峰值出现在哪一刻？',weight='bold',fontsize=23)
fig.text(.046,.876,'D57 四足仿真   /   5 kHz 单脚垂向力   /   放行后四秒   /   事后分段复核',color=ink,fontsize=12)
raw=read('peak-context.csv')
pairs={(r['parent'],r['card'],r['arm']):r for r in raw if r['phase']=='I' and int(r['parent'])>=80}
ids=sorted({(i,c)for i,c,t in pairs if t=='blind'})
assert len(ids)==18
for i,c in ids:
    for threshold in (1,5,10):
        assert float(pairs[i,c,'base']['gap%d_ms'%threshold])>=20 and float(pairs[i,c,'base']['span%d_ms'%threshold])<=10
        assert float(pairs[i,c,'blind']['span%d_ms'%threshold])>=40
key=['touch1_N','support1_N']
ax=fig.add_axes([.072,.286,.33,.442])
fig.text(.046,.795,'A   刚触地时的冲击大幅下降',weight='bold',fontsize=15)
fig.text(.046,.750,'9 个新起点 × 两种停长，各取一组最大值再求中位数',fontsize=10.6,color=ink)
for k,(name,arm,color) in enumerate([('受限转移','base',blue),('提前固定','blind',jade)]):
    y=[statistics.median(float(pairs[i,c,arm][a])for i,c in ids) for a in key]
    xs=np.arange(2)+(.17 if k else -.17)
    ax.bar(xs,y,width=.305,color=color,label=name,zorder=3)
    for j,v in enumerate(y):ax.text(xs[j],v+9,f'{v:.1f}',ha='center',color=color,weight='bold',fontsize=14)
ax.set_ylim(0,365);ax.set_xticks([0,1],['触地后前 10 ms','连续受力 40 ms 后']);ax.set_yticks([0,100,200,300]);ax.set_ylabel('力  /  N')
ax.grid(axis='y',color='#dae5e9',lw=.8);ax.tick_params(length=0,pad=8);ax.legend(frameon=False,loc='upper right',fontsize=11)
z=read('93-force.csv')
fig.text(.491,.795,'B   93 号短停时，尖峰发生在支撑脚上',weight='bold',fontsize=15)
fig.text(.491,.750,'同一只左前脚，按放行后的实际时钟对齐，未做平滑',fontsize=10.6,color=ink)
ax=fig.add_axes([.53,.286,.427,.442]);ax.set_ylim(0,296);ax.set_xlim(1880,2020)
for arm,name,color,off in [('early_fixed','提前固定',jade,(11,9)),('early','提前自适应',orange,(-60,8))]:
    row=np.array([[float(a['ms']),float(a['FL_N'])]for a in z if a['arm']==arm])
    ax.plot(row[:,0],row[:,1],lw=2.05,color=color,label=name)
    mx=row[row[:,1].argmax()]
    ax.scatter(*mx,color=color,s=38,zorder=5)
    ax.annotate(f'{mx[1]:.1f} N',xy=mx,xytext=off,textcoords='offset points',weight='bold',fontsize=12,color=color)
ax.grid(axis='y',color='#dae5e9',lw=.8);ax.tick_params(length=0,pad=8);ax.set_xticks([1880,1920,1960,2000]);ax.set_ylabel('力  /  N')
ax.legend(frameon=False,loc='upper left',fontsize=10);ax.set_xlabel('放行后时间  /  ms')
fig.text(.047,.139,'提前固定后，18 组的最大力均出现在已连续受力的脚上。右图自适应尖峰出现时，左前脚已经连续受力 341 ms。',fontsize=12.5,weight='bold',color=navy)
fig.text(.047,.080,'左图以足力连续不超过 1 N 达 20 ms 后重新受力界定触地。另试 5 N 和 10 N，峰值所属阶段不变。两图来自不同对照批次。',fontsize=10.8,color=ink)
fig.savefig(dest/'peak-context.png',dpi=145)
plt.close(fig)
