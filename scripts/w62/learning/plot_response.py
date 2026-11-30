"""Plot the actual first-event W62 controller response in the six matched B0 trajectories."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def plot(source,prefix,qa_directory=None):
    records=json.loads(source.read_text())["comparisons"]
    modes=("0","1")
    styles={"0":("#166a8d","o"),"1":("#b65b11","s")}
    panels=(("command_delta_rad_l2","Command difference (rad)"),("wbc_force_difference_N_l2","Solved force difference (N)"))
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["DejaVu Sans","Arial","Helvetica"],"font.size":8,"axes.spines.right":False,"axes.spines.top":False,
        "axes.linewidth":.7,"legend.frameon":False,"pdf.fonttype":42,"svg.fonttype":"none"})
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.12))
    fig.subplots_adjust(left=.10,right=.98,top=.76,bottom=.26,wspace=.32)
    for ax,(field,label),letter in zip(axes,panels,("a","b")):
        for mode in modes:
            row=records[mode]
            x=np.array([s["offset_s"] for s in row["samples"]])*1000.
            y=np.array([s[field] for s in row["samples"]])
            cut=(min(row["event_end_s"])-row["start_s"])*1000
            after=x>=cut
            color,shape=styles[mode]
            ax.plot(x,y,color=color,linewidth=1.35)
            ax.scatter(x[~after],y[~after],marker=shape,s=25,color=color,zorder=3)
            ax.scatter(x[after],y[after],marker=shape,s=25,facecolors="white",edgecolors=color,linewidths=1.25,zorder=3)
        ax.text(-.16,1.05,letter,transform=ax.transAxes,fontweight="bold",fontsize=11)
        ax.set_xlabel("Time after decision (ms)")
        ax.set_ylabel(label)
        ax.set_xlim(-12,365)
        ax.set_xticks([0,50,100,200,350])
        ax.tick_params(length=3,width=.65)
        ax.grid(axis="y",color="#d9dfe2",linewidth=.55)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=-.035*ax.get_ylim()[1])
    legend=[Line2D([0],[0],marker="o",color=styles["0"][0],linewidth=1.4,label="Ordinary and targeted transfer"),
            Line2D([0],[0],marker="s",color=styles["1"][0],linewidth=1.4,label="Four-foot hold")]
    fig.legend(handles=legend,loc="upper center",bbox_to_anchor=(.5,.97),ncol=2,columnspacing=2.)
    fig.text(.10,.06,"Open markers include a subsequent decision in at least one trajectory of the pair.",fontsize=7.6,color="#333d44")
    fig.canvas.draw()
    rects=[a.get_position().bounds for a in axes]
    if not np.allclose(np.array(rects)[0,1:],np.array(rects)[1,1:],atol=1e-6):
        raise ValueError("Physical-response panels are misaligned")
    if qa_directory:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,json_out=str(qa_directory/"layout.json"),strict=True)
    prefix.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(prefix.with_suffix(".pdf"),metadata={"Title":"W62 initial event response","Subject":"Three W62 B0 mode contrasts from six matched real Go2 simulation trajectories. Differences are 12-component Euclidean norms at the same physical clock."})
    fig.savefig(prefix.with_suffix(".svg"))
    fig.savefig(prefix.with_suffix(".png"),dpi=600)
    return fig


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("output_prefix",type=Path)
    p.add_argument("--qa-directory",type=Path)
    args=p.parse_args()
    plot(args.source,args.output_prefix,args.qa_directory)

