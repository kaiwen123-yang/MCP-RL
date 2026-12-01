"""Draw measured, registered learning curves when a complete node disposition is available."""
import json
from pathlib import Path

from s1_w59_learner_critic import atomic_json
from w62.learning.policy import SPEC


def read(path):
    return json.loads(path.read_text())


def draw(worker):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np

    nodes=SPEC["curve_nodes"]
    end=worker.ledger/"training-lifecycle.json"
    terminal={r["head"]:r for r in read(end)["heads"]} if end.exists() else {}
    methods=SPEC["training_methods"];seeds=SPEC["learning_seeds"];cases=SPEC["scenarios"]
    colors=["#166a8d","#b65b11","#348763"]
    shapes=["o","s","^"]
    available={};references={}
    for method in ("zero-actor","fixed-b0"):
        head=method+"-s6201"
        for case in cases:
            p=worker.dest/"curve-metrics"/head/(f"w62-e-curve-{head}-v000-{case}.json")
            if p.is_file():
                r=read(p);references[(method,case)]=dict(return_sum=r["original_event_return"],physical_s=r["deterministic_trajectory_s"],
                    terminal=r["terminal_kind"],task_success=r["task_success"],evidence=str(p.relative_to(worker.dest)))
    reference_map={m+"/"+c:r for (m,c),r in references.items()}
    for node in nodes:
        disposition=[]
        for method in methods:
            for seed in seeds:
                head=method.lower()+"-s"+str(seed)
                for case in cases:
                    name=f"w62-e-curve-{head}-v{node//256:03d}-{case}"
                    path=worker.dest/"curve-metrics"/head/(name+".json")
                    if path.exists():
                        m=read(path);available[(method,seed,case,node)]=m
                        state="observed_return" if m["original_event_return"] is not None else "no_closed_event_reward"
                    elif head in terminal and not (worker.ledger/head/f"freeze-{node:05d}.json").exists():
                        state="blocked_before_checkpoint"
                    else:
                        explicit=worker.ledger/head/(name+".json")
                        if explicit.exists() and not read(explicit).get("physical_steps"):
                            state="technical_without_measured_trajectory"
                        else:
                            state="awaiting_curve"
                    disposition.append(dict(head=head,case=case,node=node,status=state))
        out=worker.dest/"learning-curves"/f"through-{node:05d}"
        persisted=out/"node.json"
        if persisted.exists() and read(persisted).get("untrained_reference",{})==reference_map:continue
        if any(r["status"]=="awaiting_curve" for r in disposition):continue
        out.mkdir(parents=True,exist_ok=True)
        previous=[n for n in nodes if n<=node]
        if not any(v.get("original_event_return") is not None for v in available.values()):
            atomic_json(out/"node.json",dict(node=node,disposition=disposition,figure=None,untrained_reference=reference_map));continue
        with plt.rc_context({"font.family":"sans-serif","font.sans-serif":["DejaVu Sans","Arial"],"font.size":7.5,
               "axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":.7,"pdf.fonttype":42,"svg.fonttype":"none"}):
            fig,axes=plt.subplots(2,5,sharex=True,sharey=True,figsize=(7.2,3.5))
            fig.subplots_adjust(left=.09,right=.99,bottom=.23,top=.79,wspace=.22,hspace=.31)
            for col,method in enumerate(methods):
                for row,case in enumerate(cases):
                    ax=axes[row,col]
                    for baseline,style in (("zero-actor",":"),("fixed-b0","--")):
                        current=references.get((baseline,case),{}).get("return_sum")
                        if current is not None:ax.axhline(current,color="#55585a",linestyle=style,lw=.7,zorder=0)
                    for si,seed in enumerate(seeds):
                        scores=[];items=[]
                        for n in previous:
                            m=available.get((method,seed,case,n))
                            scores.append(m["original_event_return"] if m and m["original_event_return"] is not None else np.nan)
                            items.append(m)
                        ax.plot(np.asarray(previous)/1024,scores,color=colors[si],alpha=.7,linewidth=.75)
                        for n,y,m in zip(previous,scores,items):
                            if not np.isfinite(y):continue
                            ax.scatter(n/1024,y,marker=shapes[si],s=15,linewidths=.9,edgecolor=colors[si],
                                       facecolor=colors[si] if m["task_success"] else "white",zorder=3)
                    if row==0:ax.set_title(method,fontsize=8.3,fontweight="semibold")
                    if col==0:ax.set_ylabel("Case "+case+"\nEvent return")
                    ax.grid(axis="y",color="#d9dfe2",linewidth=.45)
                    ax.tick_params(length=2.4,width=.6,pad=2)
                    ax.set_xticks([2,4,8],["2,048","4,096","8,192"],rotation=25)
                    ax.set_xlim(1,9)
            handles=[Line2D([],[],color=colors[i],marker=shapes[i],linewidth=.8,markersize=4,label=str(s)) for i,s in enumerate(seeds)]
            handles.extend(Line2D([],[],color="#55585a",ls=ls,lw=.9,label=label)
                           for key,label,ls in (("zero-actor","Zero actor",":"),("fixed-b0","Fixed B0","--"))
                           if any(method==key and v["return_sum"] is not None for (method,case),v in references.items()))
            fig.legend(handles=handles,loc="upper center",ncol=len(handles),frameon=False,title="Learning seed and untrained references",bbox_to_anchor=(.5,1.01))
            fig.text(.5,.105,"Distinct real events used for training",ha="center")
            fig.text(.09,.031,"Filled points completed the route. Open points show measured returns at earlier endings.",fontsize=7.)
            fig.savefig(out/"curves.png",dpi=400)
            fig.savefig(out/"curves.svg")
            plt.close(fig)
        atomic_json(out/"node.json",dict(node=node,disposition=disposition,figure="curves.png",
            untrained_reference=reference_map,
            unit="Sum of original event rewards over each real deterministic evaluation. Each point is one head and case.",
            source_metrics=str(worker.dest/"curve-metrics")))

