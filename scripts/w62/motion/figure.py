"""Render registered-cell loading and the two observed cross-foot footprint intersections."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
BCOL='#277197';RCOL='#C56A36';ACC='#496A55'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.labelcolor':'#303735','text.color':'#202824'})


def draw(root,output,qa=None):
    fig,axes=plt.subplots(2,2,figsize=(8,5.05),layout=None)
    fig.subplots_adjust(left=.09,right=.982,bottom=.19,top=.9,hspace=.66,wspace=.38)
    for col,c in enumerate('AB'):
        q=root/f'w62-b0-dev-v1-{c}'/'query'
        h=json.loads((q/'result.json').read_text())['history']
        key=np.asarray(h['target_key'])
        r=h['pairs'][0]
        events={e['event_id']:e for e in h['world_events']}
        pair=[events[r[k]] for k in ('source_id','release_id','target_id')]
        tm=[];force=[]
        for f in sorted(q.glob('material-*.npz')):
            with np.load(f) as z:
                cells=z['cells']
            data=cells[(cells[:,1]==key[0])&(cells[:,2]==key[1])]
            if len(data):
                tm.extend(data[:,0])
                force.extend(np.where((data[:,9]>0)[:,None] & (data[:,10,None]==[1,3]),data[:,12,None],0.))
        ax=axes[0,col]
        force=np.asarray(force)
        ax.set_box_aspect(.53)
        ax.axvspan(r['release_s'],r['target_s'],color='#E6EDE7',zorder=0)
        ax.plot(tm,force[:,0],color=BCOL,lw=1.)
        ax.plot(tm,force[:,1],color=RCOL,lw=1.,linestyle=(0,(4,1.4)))
        ax.set(xlim=(6,22),ylim=(-.5,50),xlabel='Video / simulation time (s)',ylabel='Cell normal force (N)',
               xticks=[6,10,14,18,22],yticks=[0,15,30,45])
        ax.set_title(f'Case {c}     Free interval {r["gap_s"]:.3f} s',loc='left',fontsize=10,weight='bold',pad=8)
        ax.grid(axis='y',color='#D8DEDA',lw=.55)
        ax.set_axisbelow(True)
        fp=axes[1,col]
        fp.set_box_aspect(.53)
        # Same x/y scale and world origin within the registered cell in both panels.
        fp.set(xlim=(-50,70),ylim=(-29,34.6),xlabel='x from cell corner (mm)',
               ylabel='y from cell corner (mm)',xticks=[-40,-20,0,20,40,60],yticks=[-20,0,20])
        xy=[(np.asarray(x['sole_xy'])-.02*key)*1000 for x in pair]
        half=np.sqrt(.001)*500.
        areas=[]
        for p in xy[:2]:
            low=np.maximum.reduce([p-half,xy[2]-half,np.zeros(2)])
            high=np.minimum.reduce([p+half,xy[2]+half,np.full(2,20.)])
            areas.append((np.prod(np.maximum(0,high-low)),low,high))
        chosen=int(np.argmax([s[0] for s in areas]))
        area,low,high=areas[chosen]
        if abs(area-r['overlap_m2']*1e6)>1e-6:raise ValueError('World footprint area differs from event receipt')
        fp.add_patch(Rectangle((0,0),20,20,fill=False,ec='#333A37',lw=1.2))
        fp.add_patch(Rectangle(low,*(high-low),facecolor='#A1B7A4',alpha=.8))
        for center,color,ls in ((xy[chosen],BCOL,'-'),(xy[2],RCOL,'--')):
            fp.add_patch(Rectangle(center-half,2*half,2*half,fill=False,ec=color,lw=1.3,ls=ls))
        fp.set_title(f'Footprint overlap {area:.1f} mm²',loc='left',fontsize=10,pad=8)
    handles=[Line2D([],[],color=BCOL,lw=1.4,label='Front right'),Line2D([],[],color=RCOL,ls='--',lw=1.4,label='Hind right'),
             Patch(fc='#E6EDE7',label='Free interval'),Patch(fc='#A1B7A4',label='Reload overlap')]
    fig.legend(handles=handles,loc='lower center',ncol=4,bbox_to_anchor=(.52,.027),frameon=False)
    fig.canvas.draw()
    if qa is not None:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,json_out=qa/'alignment.json')
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/'registered-cell-evidence.pdf')
    fig.savefig(output/'registered-cell-evidence.png',dpi=220)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('destination',type=Path);p.add_argument('--qa',type=Path)
    a=p.parse_args();draw(a.root,a.destination,a.qa)
