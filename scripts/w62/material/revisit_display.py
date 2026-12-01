"""Tabulate actual registered cross-foot loads and plot the two distinct exposure scales."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from w62.material.revisit_results import OUT,SPEC,TAGS,read

NAMES=dict(frozen_PANN="Frozen PANN",ordinary_KV="Ordinary KV",spectrum_nnls="Spectrum NNLS",embedding="Embedding",
           conditional_lowrank="Conditional low-rank",world_response="World response")


def write_table(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def main(qa):
    d=read(OUT/'registered-revisit.json');rows=d['per_registered_reload']
    table=[];materials=[]
    for r in rows:
        for k in TAGS:
            v=r['methods'][k];early=v['last_observation_only']
            table.append(dict(source=r['window'],material=r['material'],case=r['case'],original_gap=r['original_gap_regime'],
                original_match=r['matched'],model=k,FR_source_event=r['source_id'],FR_release_event=r['release_id'],
                RR_reload_event=r['RR_id'],release_s=r['release_s'],reload_s=r['RR_s'],gap_s=r['gap_s'],
                shared_area_mm2=r['overlap_mm2'],nominal_sole_area_m2=.001,square_halfwidth_mm=r['half_width_m']*1000,
                whole_RR_measured_N=r['measured_RR_N'],target_cell_measured_N=r['real_cell_normal_N'],
                measured_boundary_whole_RR_prediction_N=v['conditioned_on_observed_sole_RR_N'],error_N=v['error_given_measured_boundary_N'],
                measured_boundary_cell_prediction_N=v['predicted_single_target_cell_N'],cell_reference_preload_residual_mm=r['actual_preload_residual_mm'],
                cell_predicted_preload_residual_mm=v['free_surface_before_reload_mm'],real_raw_cell_normal_compression_MPa=r['diagnostic_compressive_sigma11_MPa'],
                model_raw_cell_normal_compression_MPa=v['target_cell_constitutive_sigma11_compression_MPa'],
                last_observed_s=early['last_observed_clock_s'],last_observed_whole_RR_N=early['last_observed_RR_Fz_N'],
                prior_only_at_actual_clock_RR_N=early['predicted_RR_N_at_actual_clock'],
                next_fixed_grid_s=early['fixed_grid_clock_s'],prior_only_at_fixed_grid_RR_N=early['predicted_RR_N_fixed_next_8ms'],
                measured_at_fixed_grid_RR_N=early['observed_RR_N_fixed_next_8ms']))
    for method,s in d['material_balanced_estimates']['all'].items():
        for m,r in s['by_material'].items():
            materials.append(dict(model=method,material=m,exposure_paths=",".join(r['paths']),**{k:v for k,v in r.items() if k!='paths'}))
    write_table(OUT/'registered-reload-events.csv',table)
    write_table(OUT/'registered-revisit-materials.csv',materials)
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["DejaVu Sans","Arial","Helvetica"],"font.size":7.4,
        "axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":.75,
        "legend.frameon":False,"pdf.fonttype":42,"svg.fonttype":"none"})
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.04))
    fig.subplots_adjust(left=.195,right=.975,top=.74,bottom=.26,wspace=.55)
    method_order=SPEC['methods'];values=d['material_balanced_estimates']['all']
    x0=[values[k]['equal_material_then_equal_window']['conditioned_bearing_force_RMSE_N'] for k in method_order]
    x1=[values[k]['equal_material_then_equal_window']['prospective_eight_ms_bearing_RMSE_N'] for k in method_order]
    local=[];masked=[]
    for r in rows:
        m=r['methods'];local.append(abs(m['world_response']['error_given_measured_boundary_N']))
        private=abs(m['world_response-private']['error_given_measured_boundary_N'])
        reset=abs(m['world_response-reset']['error_given_measured_boundary_N'])
        if abs(private-reset)>1.e-8:raise ValueError("Private and reset differ; separate their marks")
        masked.append(private)
    patterns=[(x0,x1,[NAMES[s] for s in method_order],"Measured boundary","8 ms ahead","Bearing-force RMSE (N)","Whole query"),
              (local,masked,[f"{r['material']} {r['case']}" for r in rows],"Shared history","Private or reset","Absolute whole-foot error (N)","At RR reload")]
    for ax,(a,b,ticks,lab_a,lab_b,unit,title),letter in zip(axes,patterns,'ab'):
        y=np.arange(len(ticks))[::-1]
        ax.hlines(y,a,b,colors="#bac5c9",linewidth=1.2)
        ax.scatter(a,y,s=27,marker="o",color="#007488",label=lab_a,zorder=3)
        ax.scatter(b,y,s=26,marker="s",facecolors="white",edgecolors="#ad510d",linewidth=1.25,label=lab_b,zorder=3)
        ax.set_yticks(y,ticks);ax.tick_params(length=3,width=.65)
        ax.set_xlim(0,max(b+a)*1.1);ax.set_ylim(-.6,max(y)+.6)
        ax.set_xlabel(unit);ax.grid(axis="x",color="#e0e5e6",linewidth=.6);ax.set_axisbelow(True)
        ax.set_title(title,loc="left",fontsize=8.4,fontweight="bold",pad=29)
        ax.text(-.19,1.215,letter,transform=ax.transAxes,fontweight='bold',fontsize=11)
        ax.legend(loc='lower left',bbox_to_anchor=(-.045,1.005),ncol=2,handletextpad=.27,columnspacing=.65,
                  borderaxespad=0,fontsize=6.7,markerscale=.82)
    fig.text(.10,.067,'Panel a weights four materials equally. Panel b includes five reloads, two outside the required recovery interval.',fontsize=7)
    baseline=d["prospective_last_measured_Fz_baseline"]["equal_material_RMSE_N"]
    fig.text(.10,.025,f"Holding the preceding measured force gives {baseline:.2f} N RMSE on the common 8 ms forecast observations.",fontsize=7)
    fig.canvas.draw()
    if qa:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,json_out=str(qa/'layout.json'),strict=True)
    stem=OUT/'registered-revisit-force'
    fig.savefig(stem.with_suffix('.pdf'))
    fig.savefig(stem.with_suffix('.svg'))
    fig.savefig(stem.with_suffix('.png'),dpi=600)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--qa',type=Path)
    main(p.parse_args().qa)

