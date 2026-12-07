"""Measured-data figures for the ATLAS information-gap feasibility experiment.

Figure1 contrasts paired OOF cluster losses and registered effect margins.
Figure2 compares only evaluated state layouts; no interpolated frontier is drawn.
"""
from argparse import ArgumentParser
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts import v5_atlas_nonlocal_gap as g


def main(qa_tools):
    summary=g.read(g.BASE/'summary_v1.json')
    out=Path('figures/v5_atlas_nonlocal_gap');out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':7,
                        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
                        'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False})
    loaded=importlib.util.spec_from_file_location('panel_alignment',Path(qa_tools)/'audit_panel_alignment.py')
    module=importlib.util.module_from_spec(loaded);loaded.loader.exec_module(module)
    contract=dict(archetype='quantitative grid',backend='Python/matplotlib',width_mm=183,
                  conclusion='Paired training-cluster evidence is bounded by the frozen full-gap test and limited matched-region coverage.',
                  figure1='Different panels show full-cohort information gap, matched-cohort gain and strict mapping-parity region contrast; units/subsets differ explicitly.',
                  figure2='Only evaluated layouts on the same6-cluster matched cohort; unequal static/compute overhead prevents a complete equal-cost claim.',
                  uncertainty='Equal-cluster mean and paired2000-resample percentile95% interval; conditional on frozen OOF fitting. Descriptive only below coverage floors.',
                  points='Every available comparison cluster shown; no independent-mother or prospective-confirmation interpretation.',
                  multiple_comparisons='No multiplicity correction; fixed conjunctive registered gates; exploratory memory endpoints separately labelled.',
                  exports=['editable PDF','editable SVG','600dpi PNG'],minimum_font_pt=7,
                  source_data=['results/v5/atlas_nonlocal_gap/figure_effects_source_v1.csv','results/v5/atlas_nonlocal_gap/figure_budget_source_v1.csv'])
    (out/'figure_contract_v1.json').write_text(json.dumps(contract,indent=2)+'\n')
    def save(fig,name):
        fig.canvas.draw()
        module.require_matplotlib_panel_alignment(fig,json_out=str(out/(name+'.alignment.json')),
                overlay_svg=str(out/(name+'.alignment.svg')),tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
        fig.savefig(out/(name+'.pdf'))
        fig.savefig(out/(name+'.svg'))
        fig.savefig(out/(name+'.png'),dpi=600)
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(7.2,3.0));fig.subplots_adjust(left=.085,right=.98,bottom=.24,top=.81,wspace=.50)
    names=[('full_gap','Information gap','NLL difference (nats)'),('gain','Auxiliary gain','CDF Brier difference'),('region','Region specificity','CDF Brier difference')]
    for i,(ax,(name,title,unit)) in enumerate(zip(axes,names,strict=True)):
        effect=summary['effects'][name];values=np.array(list(effect['cluster_values'].values()));n=len(values)
        jitter=np.linspace(-.13,.13,n);jitter=np.roll(jitter,n//3)  # deterministic display offsets; measured values unchanged
        ax.scatter(jitter,values,s=9,color='#A4AAB0',alpha=.8,zorder=2,rasterized=False)
        mean,low,high=effect['mean'],effect['low'],effect['high']
        ax.errorbar([.38],[mean],yerr=[[mean-low],[high-mean]],fmt='o',color='#246B87',capsize=3,markersize=4,lw=1.3,zorder=4)
        ax.axhline(0,color='#62686D',lw=.6);ax.axhline(effect['margin'],color='#9A6539',lw=.9,ls='--')
        ax.set_xlim(-.35,.67);ax.set_xticks([0,.38],['Clusters','Mean / CI']);ax.set_ylabel(unit,labelpad=3)
        ax.set_title(title,pad=23,fontsize=8)
        ax.text(.5,1.055,f'n = {n} clusters'+(' · below floor' if not effect['coverage_passed'] else ''),ha='center',transform=ax.transAxes,fontsize=7)
        ax.text(-.16,1.27,chr(97+i),transform=ax.transAxes,weight='bold',fontsize=8)
    fig.text(.5,.065,'Positive differences favor the auxiliary/probe. Dashed lines: frozen effect margins.\nGain: 6 matched clusters; region: 4 clusters with exact mapping parity.',ha='center',fontsize=7,linespacing=1.5)
    save(fig,'paired_effects_v1')
    fig,ax=plt.subplots(figsize=(7.2,3.5));fig.subplots_adjust(left=.12,right=.96,bottom=.31,top=.86)
    colors={'A':'#535F6B','B':'#A0A7AE','C':'#246B87','D':'#A7774E','E':'#716699'}
    markers={'A':'o','B':'s','C':'^','D':'v','E':'D'}
    labels={'A':'A: 21 target angles','B':'B: 14 target angles','C':'C: 14 angles + 14 candidate distances','D':'D: 14 angles + 14 wrong-region distances','E':'E: full history + bounded probe'}
    for arm,entry in summary['matched_five_arm_risks'].items():
        score=entry['brier'];mean=score['mean'];x=entry['dynamic_state_bytes']
        ax.errorbar([x],[mean],yerr=[[mean-score['low']],[score['high']-mean]],fmt=markers[arm],
                    label=labels[arm],color=colors[arm],markersize=5,capsize=3,lw=.9)
    ax.set_xticks([224,336,1344]);ax.set_xlim(120,1460)
    ax.set_xlabel('Retained dynamic state (bytes; float64 circular/scalar encoding)',labelpad=6)
    ax.set_ylabel('Mean cumulative first-passage Brier',labelpad=6)
    ax.set_title('Evaluated state layouts · same 6 matched training clusters',fontsize=8,pad=11)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.52,.04),ncol=2,fontsize=7,columnspacing=1.5,handletextpad=.7)
    save(fig,'risk_state_budget_v1')


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('--qa-tools',required=True,type=Path);args=parser.parse_args();main(args.qa_tools)
