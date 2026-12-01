"""Trace actual post-WBC and observed contact force differences after the 256-event update in each paired training case."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


def draw(summary,clips,output):
    table=json.loads(summary.read_bytes())["pairs"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.linewidth":.7,"axes.labelsize":9.2,"pdf.fonttype":42,"svg.fonttype":"none"})
    fig,axes=plt.subplots(2,3,figsize=(9.0,5.35),sharey=True,sharex=True)
    fig.subplots_adjust(left=.09,right=.967,top=.80,bottom=.13,hspace=.47,wspace=.18)
    palette=("#176785","#b9571b")
    for column,seed in enumerate((6201,6202,6203)):
        for row,case in enumerate(("A","B")):
            ax=axes[row,column];r=table[f"{seed}/{case}"];folder=clips/str(seed)/case
            if not r["comparable_first_policy_issue"]:raise ValueError(f"Matched physical prefix unavailable for {seed}/{case}")
            with np.load(folder/"nominal-after-first-issue.npz") as n,np.load(folder/"execution-after-first-issue.npz") as e:
                a,b=n["exchange"],e["exchange"]
                if not np.array_equal(a[:,0],b[:,0]):raise ValueError("Native 500 Hz clocks disagree")
                ms=1000*(a[:,0].astype(float)-r["first_issue_s"])
                for k,(columns,color) in enumerate(((slice(30,42),palette[0]),(slice(54,66),palette[1]))):
                    diff=np.linalg.norm(a[:,columns].astype(float)-b[:,columns].astype(float),axis=1)
                    ax.plot(ms,diff,color=color,lw=1.03,ls="-" if k==0 else "--")
            cutoff=1000*(min(r["next_decision_s"])-r["first_issue_s"])
            ax.axvspan(cutoff,350,facecolor="#d9dfe4",alpha=.45,zorder=0)
            ax.axvline(cutoff,color="#77838b",lw=.55,zorder=1)
            modes=("transfer","hold","target transfer");m0,m1=r["first_modes"]
            mode=modes[m0] if m0==m1 else modes[m0]+" / "+modes[m1]
            ax.set_title(f"Seed {seed}   ·   {case}   ·   {mode}",loc="left",fontsize=9,pad=6)
            ax.set_yscale("symlog",linthresh=.01,linscale=.8);ax.set_xlim(0,350);ax.set_xticks([0,100,200,300,350])
            ax.set_ylim(-.001,10);ax.set_yticks([0,.01,.1,1,10],labels=["0","0.01","0.1","1","10"])
            ax.grid(axis="y",color="#b8c0c5",lw=.35,alpha=.6);ax.tick_params(length=3,pad=3)
    fig.text(.015,.475,"12-component force difference (N)",rotation=90,ha="center",va="center",fontsize=10)
    fig.text(.53,.045,"Time since first policy action (ms)",ha="center",fontsize=10)
    fig.text(.09,.968,"E-exec vs E-nominal after the first 256 training events",ha="left",va="center",fontsize=12,weight="semibold")
    fig.legend(handles=[Line2D([],[],color=palette[0],lw=1.5,label="Solved WBC force"),
        Line2D([],[],color=palette[1],ls="--",lw=1.5,label="Measured contact force"),
        Patch(facecolor="#d9dfe4",label="One or both policies have issued another action")],
        loc="upper left",bbox_to_anchor=(.077,.935),ncol=3,columnspacing=2.0,handlelength=1.9,frameon=False,fontsize=9)
    fig.savefig(output.with_suffix(".png"),dpi=260)
    fig.savefig(output.with_suffix(".pdf"),metadata={"Title":"Measured force differences after the first W62 policy update",
        "Subject":"E-exec versus E-nominal on six same-prefix on-policy rollouts, with subsequent policy decisions marked."})
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary",type=Path);parser.add_argument("clips",type=Path);parser.add_argument("output_prefix",type=Path)
    args=parser.parse_args();draw(args.summary,args.clips,args.output_prefix)

