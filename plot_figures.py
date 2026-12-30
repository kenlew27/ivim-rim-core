"""Native scientific charts. Only diagrams and grouped estimates are published."""
from pathlib import Path
import numpy as np, matplotlib as mpl, json
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from PIL import Image
import io
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results',type=Path,help='Directory of authorized local evaluation outputs')
parser.add_argument('--out',type=Path,default=Path('figures'))
parser.add_argument('--summaries',type=Path,help='Private JSON with rounded S1 Table I and B entries')
args=parser.parse_args()
root=args.results
out=args.out
out.mkdir(parents=True,exist_ok=True)
load=lambda n:json.loads((root/(n+'.json')).read_text())
dark='#102c42';blue='#1264a1';orange='#b8400d';green='#007565';slate='#56677b';purple='#714981'
mpl.rcParams.update({'font.family':'Arial','font.size':9,'mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic','mathtext.bf':'Arial:bold','text.color':dark,'axes.labelcolor':dark,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':slate,'xtick.labelsize':8,'ytick.labelsize':8,'xtick.color':dark,'ytick.color':dark,'axes.linewidth':.65})
def save(fig,n,dpi=480):
    f=io.BytesIO();fig.savefig(f,format='png',dpi=dpi,facecolor='white')
    im=Image.open(f).convert('RGB')
    path=out/f'Fig{n}.tif'
    im.save(path,dpi=(dpi,dpi),compression='tiff_lzw')
    assert path.stat().st_size<10000000 and im.height/dpi<8.75 and im.width/dpi<7.51
    fig.savefig(out/f'Fig{n}.png',dpi=126)
    plt.close(fig)
    print(n,im.size,path.stat().st_size,flush=True)
fig=plt.figure(figsize=(7.25,3.7))
ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
def block(x,y,w,h,title,txt,color=blue,bg='#f0f7fc'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.004,rounding_size=.014',fc=bg,ec=color,lw=.85))
 ax.text(x+w/2,y+h*.74,title,ha='center',va='center',weight='bold',color=color,fontsize=9.7)
 ax.text(x+w/2,y+h*.347,txt,ha='center',va='center',linespacing=1.3,fontsize=9.2)
def link(x,y,x2,y2,color=slate,dash=False):
 ax.annotate('',xy=(x2,y2),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',color=color,linestyle='--' if dash else '-',lw=1.15,mutation_scale=10))
ax.text(.02,.92,'1   Estimate IVIM parameters',color=blue,fontsize=11.5,weight='bold')
ax.text(.55,.92,'2   Refine the maps',color=green,fontsize=11.5,weight='bold')
ax.plot([.02,.507],[.88,.88],color=blue,lw=1.2);ax.plot([.55,.978],[.88,.88],color=green,lw=1.2)
block(.022,.528,.191,.27,'Input','Eight normalized\ndiffusion signals')
block(.256,.528,.25,.27,'Encoder','Voxelwise MLP or\nspatial CNN')
block(.552,.528,.199,.27,'Spatial refiner','Supervised\nresidual U-Net',green,'#eef8f4')
block(.795,.528,.183,.27,'Output','Refined maps\nof f, $D_t$ and D*',green,'#eef8f4')
for a,b in [(.218,.252),(.51,.548),(.755,.791)]:link(a,.66,b,.66)
block(.025,.095,.474,.258,'Encoder training','The IVIM decoder reconstructs the input signal\nfrom f, $D_t$ and D*. Minimize reconstruction error.',slate,'#f6f8fa')
block(.556,.095,.419,.258,'Refiner training','Freeze the encoder. Compare maps with\nreferences, weighting tumor voxels by γ.',slate,'#f6f8fa')
link(.381,.519,.381,.36,slate,True);link(.655,.519,.655,.36,slate,True)
ax.text(.53,.424,'f, $D_t$ and D*',color=slate,ha='center',weight='bold',fontsize=9)
save(fig,1)
orange='#ad430e';blue='#145888'
if args.summaries:
    summary=json.loads(args.summaries.read_text(encoding="utf-8-sig"))
    # Values as printed in S1 Table I, panels E–G and J. Both panels use the CPU replay.
    fig,(a,b)=plt.subplots(1,2,figsize=(7.45,3.79),gridspec_kw={'width_ratios':[1.09,1]})
    fig.subplots_adjust(left=.148,right=.979,bottom=.18,top=.757,wspace=.48)
    styles=[(blue,'o','CNN'),(orange,'D','MLP')]
    fig.legend(handles=[Line2D([],[],ls='',marker=m,color=c,label=t,ms=5.6) for c,m,t in styles],
               loc='upper center',bbox_to_anchor=(.519,1.01),ncol=2,columnspacing=2.7,frameon=False)
    for ax,title in [(a,'a   Lower voxel error and\nhigher contrast error'),(b,'b   Regional bias in D*')]:
     ax.set_axisbelow(True);ax.grid(axis='x',lw=.6,color='#d7e1e8')
     ax.tick_params(length=2,pad=4,labelsize=8.65)
     ax.set_title(title.replace('\\\n','\n'),loc='left',weight='bold',fontsize=10.1,pad=8)
    counts=summary['counts']
    for j,row in enumerate(counts):
     for i,(k,n) in enumerate(row):
        c,marker,_=styles[i]
        y=2-j+.145*(1-2*i)
        p=k/n;z=1.95996398454
        mid=(k+z*z/2)/(n+z*z)
        d=z*np.sqrt(n*p*(1-p)+z*z/4)/(n+z*z)
        a.errorbar(p*100,y,xerr=[[100*(p-mid+d)],[100*(mid+d-p)]],marker=marker,color=c,ls='none',lw=1.4,capsize=3,ms=5.1)
        a.text(81.3,y,f'{k}/{n}',va='center',ha='left',color=c,fontsize=8.4,weight='bold')
    a.set(yticks=[2,1,0],yticklabels=['Relative RMSE','RMSE in\nphysical units','Relative RMSE\n≥10 pixels per\nregion'],xticks=[50,60,70,80],xlim=(49,91),ylim=(-.48,2.48))
    a.set_xlabel('Slices meeting both criteria (%)',labelpad=7)
    bias=summary['bias']
    b.axvline(0,lw=.92,ls='--',color=slate);b.axhline(1.5,color='#d7e1e8',lw=.66)
    for j,row in enumerate(bias):
     for i,(mu,sd) in enumerate(row):
        c,marker,_=styles[i]
        b.errorbar(mu,3-j+.145*(1-2*i),xerr=sd,marker=marker,color=c,ls='none',lw=1.4,capsize=3,ms=5.1)
    b.set(yticks=[3,2,1,0],yticklabels=['Rim, before','Rim, after','Core, before','Core, after'],xticks=[-20,-10,0,10,20],xlim=(-21,22),ylim=(-.53,3.53))
    b.set_xlabel(r'Estimate − reference ($10^{-3}$ mm$^2$/s)',labelpad=6)
    save(fig,2)
    # S1 Table B. Each point is a fit, never an average over seeds.
    fig,axes=plt.subplots(1,2,figsize=(7.3,3.86),sharey=True)
    fig.subplots_adjust(left=.115,right=.973,bottom=.18,top=.725,wspace=.11)
    for j,ax in enumerate(axes):
     earlier,repeated,before,orig=summary['gamma'][j]
     ax.set_axisbelow(True);ax.grid(axis='y',lw=.55,color='#d7e1e8')
     ax.axvline(5,ls=':',color=slate,lw=.8)
     ax.plot([2,5,10],earlier,'o--',ms=5.4,color=slate,mfc='white',lw=1.45,label='Earlier sweep')
     ax.plot([2,5,10],repeated,'s-',ms=5.1,color=blue,lw=1.6,label='Repeated sweep')
     ax.plot(5,before,marker='^',color=orange,ls='',ms=7,label='Seed before Stage 1')
     ax.plot(5,orig,marker='D',color=green,ls='',ms=5.7,label='Original checkpoint')
     ax.set(xticks=[2,5,10],xlim=(1.15,10.85),ylim=(.073,.0975),yticks=np.arange(.075,.096,.005))
     ax.set_title(['a   CNN encoder','b   MLP encoder'][j],loc='left',fontsize=10.7,pad=8,weight='bold')
     ax.set_xlabel('Tumor weight γ',labelpad=6)
     if j==0:
        ax.set_ylabel('Mean total test rRMSE',labelpad=6,fontsize=10)
        fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.53,.987),ncol=4,frameon=False,columnspacing=1.4,handlelength=2,fontsize=9)
    save(fig,5)
# Purely algebraic illustration, independent of the challenge and fitted models.
from matplotlib.patches import Rectangle
fig=plt.figure(figsize=(7.32,4.4))
fig.text(.5,.936,'Two regions with constant values',ha='center',weight='bold',fontsize=13)
fig.text(.5,.876,r'64 rim pixels and 36 core pixels   •   D* in $10^{-3}$ mm$^2$/s',ha='center',fontsize=10)
for j,(name,rim,core) in enumerate([('Reference',30,10),('Estimate A',36,22),('Estimate B',20,10)]):
 mid=.178+.322*j
 ax=fig.add_axes([mid-.113,.354,.226,.376]);ax.axis('off');ax.set(xlim=(0,10),ylim=(0,10),aspect='equal')
 ax.add_patch(Rectangle((0,0),10,10,facecolor=blue))
 ax.add_patch(Rectangle((2,2),6,6,facecolor='#e5eff6'))
 ax.text(5,9,f'Rim   {rim}',ha='center',va='center',color='white',weight='bold',fontsize=10)
 ax.text(5,5,f'Core   {core}',ha='center',va='center',weight='bold',fontsize=11)
 ax.set_title(name,fontsize=11.8,weight='bold',pad=9)
 err=np.sqrt((64*((rim-30)/30)**2+36*((core-10)/10)**2)/100)
 rec=100*(rim-core)/20
 for i,(label,color) in enumerate([(f'Rim − core   {rim-core}',dark),(f'Recovery   {rec:.0f}%',dark),(f'Voxel rRMSE   {err:.3f}',green),(f'Contrast error   {abs(rec-100):.0f} pp',orange)]):
    fig.text(mid,.288-.075*i,label,ha='center',fontsize=10.2,color=color,weight='bold' if i>=2 else 'normal')
save(fig,'E')

if root is None:
    print('Figs 3, 4, 6 and S1 Fig B require --results. Figs 2 and 5 require --summaries.')
    raise SystemExit(0)
x=load('evaluation_detailed');nlls=load('nlls_subset_results');o=load('ood_evaluation')
methods=[('cnn','CNN-PIA',blue,'o'),('cnn_ref','Refined CNN',blue,'s'),('mlp','MLP-PIA',orange,'^'),('mlp_ref','Refined MLP',orange,'D'),('nlls','NLLS',dark,'X')]
for n,score,lab in [(3,'composite_total','Total'),(4,'composite_tumor','Tumor')]:
 fig,ax=plt.subplots(figsize=(7.1,4.54));fig.subplots_adjust(left=.113,right=.982,bottom=.177,top=.863)
 labels=x['noise_levels'][-7:];ix=np.arange(7)
 ax.set_axisbelow(True);ax.grid(axis='y',lw=.5,color='#d7e1e8')
 for j,(k,title,c,sym) in enumerate(methods):
    series=nlls['nlls'][score] if j==4 else x['methods'][k][score]
    xx=np.array([labels.index(v) for v in nlls['noise_levels']]) if j==4 else ix
    mu,sd=[np.array(series[item][-7:]) for item in ['mean','std']]
    ax.errorbar(xx+(j-2)*.055,mu,yerr=sd,color=c,marker=sym,ls=['--','-','--','-','none'][j],ms=5.1,mfc=('white' if j in (0,2) else c),lw=1.35,elinewidth=.75,capsize=2.2,label=title,clip_on=False)
 ax.set_xticks(ix,[str(round(1/z))+'\n'+str(z) for z in labels])
 ax.set_xlabel('Nominal signal-to-noise ratio (upper row) and relative noise scale σ (lower row)',labelpad=6)
 ax.set_ylabel(lab+' composite rRMSE',fontsize=10,labelpad=6)
 ax.set_xlim(-.32,6.25);ax.set_ylim(-.016,1.72 if n==3 else 1.18)
 ax.legend(loc='lower center',bbox_to_anchor=(.49,1.04),ncol=5,frameon=False,fontsize=8.6,columnspacing=1.38,handlelength=2)
 save(fig,n)
fig=plt.figure(figsize=(7.4,3.12));gs=fig.add_gridspec(1,3,left=.087,right=.983,bottom=.16,top=.76,wspace=.38)
for j in range(3):
 ax=fig.add_subplot(gs[j]);ax.set_axisbelow(True);ax.grid(axis='y',lw=.5,color='#d7e1e8')
 labels=[['Base','Necr.','Hyper.','Rim'],['f','f′',r'$D_t$',r'$D_t$′'],['f',r'$D_t$',r'$D^*$']][j]
 for i,(mk,ml,c,marker) in enumerate(methods):
    if j==0:vv=[o['conditions'][d][mk]['composite_tumor'] for d in ['id','ood_necrotic','ood_hypervascular','ood_heterogeneous']]
    elif j==1:vv=[o['conditions'][d][mk][p+'_nontumor'] for p in ['f','Dt'] for d in ['id','ood_background']]
    else:vv=[o['heterogeneous_rim_core'][mk][p]['contrast_recovery_ratio'] for p in ['f','Dt','Dstar']]
    mu,sd=[np.array([r[q] for r in vv])*(100 if j==2 else 1) for q in ['mean','std']]
    ax.errorbar(np.arange(len(labels))+(i-2)*.14,mu,yerr=sd,marker=marker,mfc='white' if i in (0,2) else c,ms=3.8,color=c,lw=.8,ls='none',label=ml,capsize=1.4)
 ax.set_xlim(-.51,len(labels)-.5);ax.set_xticks(range(len(labels)),labels);ax.tick_params(length=2,pad=2)
 ax.set_title(['a   Tumor rRMSE','b   Non-tumor rRMSE','c   Contrast recovery (%)'][j],loc='left',fontsize=9.7,weight='bold',pad=8)
 if j==2:ax.axhline(100,color=slate,lw=.8,ls='--',zorder=1)
 if j==1:fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.996),ncol=5,columnspacing=1.5,handlelength=1.35,frameon=False,fontsize=8.8)
save(fig,6)

# Distribution summaries only. No per-slice points or outliers in the graphic.
fig,axs=plt.subplots(1,4,figsize=(7.46,2.04),sharey=True)
fig.subplots_adjust(left=.136,right=.977,bottom=.283,top=.789,wspace=.26)
for j,(sig,ax) in enumerate(zip([.02,.05,.1,.2],axs)):
 ax.grid(axis='x',color='#d7e1e8',lw=.45);ax.set_axisbelow(True)
 ax.set_title(f'{chr(97+j)}   SNR {int(1/sig)}',weight='bold',fontsize=10,pad=7)
 for i,(k,l,c,mrk) in enumerate(methods[:4]):
    v=x['methods'][k]['composite_total']['per_patient'][x['noise_levels'].index(sig)]
    assert len(v)==200
    lo,med,hi=np.percentile(v,[25,50,75])
    ax.errorbar(med,3-i,xerr=[[med-lo],[hi-med]],color=c,marker=mrk,ms=5,ls='',capsize=3,lw=1.75,mfc=('white' if i%2==0 else c))
 ax.set_ylim(-.49,3.49);ax.set_yticks(range(4),[r[1] for r in methods[:4]][::-1])
 ax.set_xlim(0,[.7,.8,1.,1.5][j]);ax.locator_params(axis='x',nbins=4);ax.tick_params(length=2,pad=3)
fig.text(.553,.027,'Total composite rRMSE',ha='center',fontsize=9.7)
save(fig,'B')
