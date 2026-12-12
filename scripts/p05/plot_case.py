"""Visualize the XDR-05 post-hoc audit from the checked-in data. Matplotlib with an installed CJK font."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np,csv,json
p=Path(__file__).resolve().parents[2]/'results/terrain_memory/p05'
fonts=['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC']
plt.rcParams.update({'font.family':next(f for f in fonts if f in {x.name for x in fontManager.ttflist}),'axes.unicode_minus':False,'text.color':'#173943','font.size':11})
read=lambda f:list(csv.DictReader((p/f).open(encoding='utf-8-sig')))
rows=read('xdr05-motion.csv');marks=read('xdr05-handoffs.csv')
legs=json.loads((p/'xdr05-legs.json').read_bytes())
keys=['short_brake-ppo_pd9_prep','short_brake-ppo_student_prep','hidden_hold-ppo_pd9_prep','hidden_hold-ppo_student_prep']
names=['短停 · 解析','短停 · 学生','长停 · 解析','长停 · 学生']
colors=['#c66525','#973e62','#4061ac','#038576']
fig=plt.figure(figsize=(13.6,6.15),facecolor='#f6f8f8')
fig.text(.05,.924,'第四次换支后，四条轨迹开始分化',fontsize=21,weight='bold')
fig.text(.05,.855,'XDR-05   /   软地前进，约 0.802 kg 偏心等效载荷   /   短停 0.5 s，长停 1.5 s   /   现有闭环控制器',fontsize=12,color='#42636b')
ax=fig.add_axes([.085,.245,.448,.45]);b=fig.add_axes([.676,.245,.266,.45])
for v in (ax,b):
 v.spines[:].set_visible(False);v.tick_params(length=0,pad=7,colors='#32505b',labelsize=10)
ax.grid(axis='y',color='#e4ebed');b.grid(axis='x',color='#e4ebed',zorder=0)
fig.text(.065,.741,'机身高度随放行时间变化',size=14,weight='bold')
fig.text(.598,.741,'触地后 250 ms 内最长连续共同承重',size=14,weight='bold')
for i,(key,nm,col)in enumerate(zip(keys,names,colors)):
 v=[q for q in rows if q['branch']==key and 1200<=int(q['t_ms'])<=2200]
 x=[int(q['t_ms'])/1000 for q in v];y=[float(q['z_m'])*100 for q in v]
 mark=next(float(q['last_touch_ms'])/1000 for q in marks if int(q['ordinal'])==4 and q['branch']==key)
 ax.plot(x,y,c=col,lw=2.5,label=nm,linestyle='--' if i==2 else '-')
 ax.scatter([mark],[np.interp(mark,x,y)],s=42,c=col,zorder=6,edgecolors='white',linewidth=.75)
 if i!=3:ax.scatter([x[-1]],[y[-1]],marker='x',color=col,s=72,zorder=8)
 z=legs[key]['measures']['joint']['longest_ms']
 b.barh(3-i,z,.48,color=col,zorder=3)
 b.text(z+3,3-i,f'{z:.1f}',va='center',color=col,weight='bold')
ax.set_xlim(1.20,2.20);ax.set_ylim(10,31);ax.set_yticks([10,15,20,25,30])
ax.set_xlabel('放行后时间（s）',labelpad=6);ax.set_ylabel('高度（cm）')
b.set_xlim(0,190);b.set_ylim(-.55,3.82);b.set_xticks([0,40,80,120,160])
b.set_yticks([3,2,1,0],names);b.axvline(40,color='#4b6368',ls='--',lw=1.6,zorder=4)
b.text(44,3.43,'40 ms 确认线',fontsize=10,color='#4b6368')
b.set_xlabel('持续时间（ms）',labelpad=6)
fig.text(.05,.084,'圆点表示第四次左前脚与右后脚均已触地，叉号表示记录提前结束。长停学生组继续走满 4 s。高度按 10 ms 取样，承重按 0.2 ms 原始力计算。',fontsize=10,color='#44636b')
fig.text(.05,.036,'每脚均需达到体重的 10%。本图仅描述同一初态下的四个分支，不能据此单独归因于估力、材料或载荷。',fontsize=10,color='#44636b')
fig.savefig(p/'xdr05.png',dpi=128)
