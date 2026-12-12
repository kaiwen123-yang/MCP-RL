"""Plot only measured P1 records produced by audit_p1.py."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np

base=Path(__file__).resolve().parent
buf=json.loads((base/'P1_checked.json').read_bytes())
items={(int(g['path'][-2:]),r['card'],r['arm']):r for g in buf['parents'] for r in g.get('rows',{}).values()}
labels=['原组','仅顺延','仅清斜坡','两者同时']
arms=['causal_original','postpone_only','reset_transfer_only','guard']
cards=['short_brake','hidden_hold']
parents=[0,2,4,6,1,3,5,7]
colors=['#667a97','#b66019','#74579f','#007a70']
mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'text.color':'#18304c','xtick.color':'#3a5271','ytick.color':'#3a5271'})
fig=plt.figure(figsize=(14.5,8.2),facecolor='white')
fig.text(.047,.923,'P1    禁步期间，清除转移斜坡能否恢复换支？',fontsize=20,weight='bold')
fig.text(.048,.872,f"每个父状态固定进场方向、材质与相位。短停 0.5 s，长停 1.5 s，放行后观察 4 s。已读 {len(items)}/64 支。",fontsize=11,color='#47617d')
fig.text(.048,.805,'A    逐父恢复状态和确认时刻',fontsize=13,weight='bold')
axes=fig.add_axes([.045,.17,.54,.565])
axes.set_xlim(-3.6,8.2);axes.set_ylim(8.15,-1.12);axes.axis('off')
for i,title in enumerate(labels):
    axes.text(2*i+1,-.93,title,ha='center',fontsize=11,weight='bold')
    axes.text(2*i+.5,-.28,'短',ha='center',fontsize=10)
    axes.text(2*i+1.5,-.28,'长',ha='center',fontsize=10)
axes.text(-3.52,-.28,'父     脚下    方向    相位',fontsize=10)
for i,p in enumerate(parents):
    info=f"{p:02d}    {'刚地' if p%2==0 else '全软'}    {'前进' if p<4 else '倒行'}    {'在途' if p%4>=2 else '空闲'}"
    axes.text(-3.52,i+.48,info,va='center',fontsize=10)
    for k,m in enumerate(arms):
        for c,j in enumerate(cards):
            x=2*k+c
            r=items.get((p,j,m))
            if r is None:txt,color='待收','#f2f3f5'
            elif r['strict_success']:txt,color=str(r['recovery_after_load_10_ms']),'#c5ece3'
            elif r.get('stop'):txt,color='中止','#f4b8b2'
            elif r['chain']['unbound']:txt,color='默认步','#f4b8b2'
            elif r.get('first_command_ms') is None:txt,color='未发','#f6d8c7'
            elif r.get('first_lift_ms') is None:txt,color='未摆','#f8e3ba'
            else:txt,color='未过','#f4cdc0'
            axes.add_patch(Rectangle((x+.025,i+.02),.95,.93,fc=color,lw=0))
            axes.text(x+.5,i+.49,txt,ha='center',va='center',fontsize=10,weight='bold' if color=='#c5ece3' else 'normal')
for x in [2,4,6]:axes.plot([x,x],[0,8],color='white',lw=3)
axes.plot([-3.5,8],[4,4],color='#7891ab',lw=.75)
for i,(y,key,title,lim) in enumerate([(.545,'end200_min_20ms_N','B    禁步末窗最弱足的 20 ms 均力（N）',(0,39)),
                                         (.19,'signed_progress_last_sample_m','C    放行后 4 s 有向净进度（m）',(0,.99))]):
    fig.text(.627,y+.26,title,fontsize=12.5,weight='bold')
    a=fig.add_axes([.65,y,.31,.215])
    a.set_ylim(*lim);a.set_xlim(-.5,3.5)
    a.tick_params(length=0,pad=5);a.grid(axis='y',color='#e0e8f0',lw=.8);a.set_axisbelow(True)
    a.set_xticks(range(4),labels)
    for k,m in enumerate(arms):
        for c,j in enumerate(cards):
            yy=[v[key] for p in parents if (v:=items.get((p,j,m))) and v['completed']]
            dx=np.linspace(-.078,.078,len(yy))+k+[-.122,.122][c]
            a.scatter(dx,yy,s=27,facecolors=colors[k] if c else 'white',edgecolors=colors[k],linewidths=1.05,zorder=3)
fig.text(.05,.122,'绿色数字为第二对角承重后，持续恢复有向速度的确认时刻（ms）。',fontsize=10,color='#425976')
fig.text(.05,.081,'未发为放行后无新提交，未摆为有提交但未起摆。默认步缺少对应上层提交。',fontsize=10,color='#425976')
handles=[Line2D([0],[0],marker='o',mfc=c,ms=6,mec='#425976',lw=0,label=l) for c,l in [('white','短停'),('#425976','长停')]]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.802,.071),frameon=False,ncol=2)
fig.text(.05,.029,'脚下材料取进入禁步时的实测状态。速度确认线为 0.10 m/s，持续 100 ms。同一父内的长短停与不同控制方法共享初态。',color='#47617d',fontsize=10)
fig.savefig(base/'P1逐父恢复.png',dpi=135)
