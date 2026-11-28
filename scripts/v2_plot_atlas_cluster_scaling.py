"""Plot cluster-paired changes from the 30-cluster fit on the unchanged unseen-protein cohort."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from scripts.v2_fit_atlas_cluster_scaling import arm_name
from scripts.v2_register_atlas_cluster_scaling import OUT


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--summary",type=Path,default=OUT/"summary.json")
    parser.add_argument("--out",type=Path,default=Path("figures/atlas_cluster_scaling_v1.pdf"))
    parser.add_argument("--alignment-tools",type=Path,help="optional local path containing audit_panel_alignment.py")
    parser.add_argument("--print-formats",type=Path,help="directory for additional editable SVG and TIFF exports")
    args=parser.parse_args()
    result=json.loads(args.summary.read_bytes())
    evidence=result["paired"]["validation_protein"]
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],"font.size":8,"pdf.fonttype":42,"svg.fonttype":"none",
                         "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.75})
    fig,axes=plt.subplots(1,3,figsize=(7.15,3.05))
    fig.subplots_adjust(left=.10,right=.983,bottom=.24,top=.71,wspace=.45)
    lines=[]
    for ax,(family,title) in zip(axes,(("T02","T02  Backbone torsion"),("T04","T04  Contact passage"),
                                     ("T11","T11  Expansion onset")),strict=True):
        ax.axhline(0,lw=.7,ls=":",color="#737579",zorder=0)
        ax.set(xlim=(-.21,2.23),xticks=[0,1,2],xticklabels=[30,60,120],xlabel="Training clusters")
        ax.ticklabel_format(axis="y",style="plain",useOffset=False)
        ax.tick_params(axis="both",length=3,color="#555555")
        ax.set_title(title,fontsize=9,loc="left",pad=6)
        for j,(model,exposure) in enumerate((("var21","equal_total"),("var21","equal_cluster"),
                                              ("ema1ns","equal_total"),("ema1ns","equal_cluster"))):
            base=arm_name(30,exposure,model)
            d=[evidence[family][arm_name(n,exposure,model)+"-"+base] for n in (60,120)]
            x=np.array([0.,1,2])+np.array([0.,1,1])*(-.105+.07*j)
            y=np.array([0.]+[v["mean"] for v in d])
            bounds=np.array([[0.,0.]]+[v["ci95"] for v in d])
            fixed=exposure=="equal_total"
            color="#2b668e" if model=="var21" else "#b65226"
            p=ax.errorbar(x,y,yerr=np.maximum(0,np.stack([y-bounds[:,0],bounds[:,1]-y])),
                fmt="o" if fixed else "s",linestyle="--" if fixed else "-",ms=3.5,
                mfc="white" if fixed else color,mec=color,color=color,linewidth=1.1,elinewidth=.7,
                capsize=1.8,zorder=3+j)
            if ax is axes[0]:
                lines.append(p)
    axes[0].set_ylabel("Score difference from 30 clusters")
    fig.legend(lines,["VAR21, fixed total","VAR21, fixed per cluster","EMA, fixed total","EMA, fixed per cluster"],
               ncol=2,loc="upper center",bbox_to_anchor=(.52,.99),frameon=False,fontsize=8,columnspacing=2)
    fig.canvas.draw()
    if args.alignment_tools:
        sys.path.insert(0,str(args.alignment_tools))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,json_out=str(args.out.with_suffix(".alignment.json")),tolerance_pt=1.5,
                                           gutter_tolerance_pt=1.5,strict=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix(".png"),dpi=300)
    if args.print_formats:
        args.print_formats.mkdir(parents=True,exist_ok=True)
        stem=args.print_formats / args.out.stem
        fig.savefig(stem.with_suffix(".svg"))
        fig.savefig(stem.with_suffix(".tiff"),dpi=600,pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)


if __name__=="__main__":
    main()
