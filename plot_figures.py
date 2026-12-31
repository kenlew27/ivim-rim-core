"""Generate all 14 figures as 600 dpi monochrome TIFFs from summary data and model specifications."""
from pathlib import Path
import argparse,io,json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--summaries',type=Path,help='Private JSON with counts, bias, gamma and optionally times')
parser.add_argument('--results',type=Path,help='Directory containing the authorized benchmark JSON files')
parser.add_argument('--out',type=Path,default=Path('figures'))
parser.add_argument('--preview',action='store_true',help='Also draw small PNG proofs')
args=parser.parse_args()
out=args.out
out.mkdir(parents=True,exist_ok=True)
mpl.rcParams.update({'font.family':'Arial','font.size':9,'mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic','mathtext.bf':'Arial:bold','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'.35','xtick.labelsize':8.5,'ytick.labelsize':8.5,'xtick.color':'black','ytick.color':'black','axes.linewidth':.65,'axes.axisbelow':True,'grid.linewidth':.5,'grid.color':'.86','legend.frameon':False,'axes.titleweight':'bold','axes.titlesize':10})
def save(fig,n):
    n={3:'I',4:'J',5:'K',6:'L'}.get(n,n)
    dest=out/f'Fig{n}.tif'
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=600,facecolor='white')
    gray=Image.open(buf).convert('L')
    gray.save(dest,dpi=(600,600),compression='tiff_lzw')
    assert gray.width==3900 and gray.height<=5250 and dest.stat().st_size<10000000
    if args.preview:fig.savefig(out/f'Fig{n}.png',dpi=135)
    plt.close(fig)
    print(dest.name,gray.size,flush=True)
def page(h):
    fig=plt.figure(figsize=(6.5,h))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis('off')
    return fig,ax
def label(x,y,t,size=9,b=False,ha='center',color='black'):
    a.text(x,y,t,fontsize=size,ha=ha,va='center',fontweight='bold' if b else 'normal',color=color,linespacing=1.22)
def box(x,y,w,h,t,bg='1',size=9,b=False):
    a.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor=bg,edgecolor='.25',linewidth=.7))
    label(x,y,t,size,b)
def arrow(x,y,tx,ty,c='.2'):
    a.annotate('',(tx,ty),(x,y),arrowprops=dict(arrowstyle='-|>',shrinkA=1.5,shrinkB=1.5,color=c,lw=.92,mutation_scale=9.5))
def axes(ax,axis='y'):
    ax.tick_params(length=2.2,pad=3)
    ax.grid(axis=axis)
def marker(m,fc='black',ms=5,ec='black'):
    return dict(marker=m,ms=ms,mfc=fc,mec=ec,mew=.95)
def handle(t,m,fc='black',ec='black',line=False):
    return Line2D([],[],ls='-' if line else '',lw=1.1,color=ec,label=t,**marker(m,fc,5,ec))
def legend(fig,items,y=.995,cols=None,size=9):
    fig.legend(handles=items,loc='upper center',bbox_to_anchor=(.5,y),ncol=cols or len(items),fontsize=size,columnspacing=1.45,handlelength=1.5,handletextpad=.48,borderaxespad=0)
fig,a=page(2.87)
for x,head in [(.02,'1   Estimate IVIM parameters'),(.535,'2   Refine parameter maps')]:
    label(x,.915,head,10.8,True,'left')
    a.plot([x,x+.445],[.842]*2,lw=.9,c='black')
for x,w,t,bg in [(.104,.17,'Eight normalized\ndiffusion signals','1'),(.345,.235,'MLP or CNN\nencoder','.935'),(.649,.225,'Residual U-Net\nrefiner','.935'),(.893,.175,'Refined maps\nof '+r'$f$, $D_t$, $D^*$','1')]:
    box(x,.655,w,.227,t,bg,9,True if bg!='1' else False)
for x,tx in [(.189,.2275),(.4625,.5365),(.7615,.8055)]:arrow(x,.655,tx,.655)
label(.50,.484,r'$f$, $D_t$, $D^*$',8.7)
for x,h,t in [(.02,'Training without parameter labels','The IVIM model reconstructs the input signals.\nThe encoder minimizes the mean squared\nerror in those signals.'),(.535,'Training with reference maps','The encoder stays fixed. The refiner minimizes\nerror in the parameter maps. Tumor voxels\nreceive a weight of γ.')]:
    label(x,.37,h,9.7,True,'left')
    label(x,.187,t,9,False,'left')
save(fig,1)
local = json.loads(args.summaries.read_text(encoding='utf8')) if args.summaries else {}
if local:
    # Fig 2. S1 Table I, panels E, F, G and J. Original checkpoints and first noise draw.
    fig,(a,b)=plt.subplots(1,2,figsize=(6.5,3.72))
    fig.subplots_adjust(left=.151,right=.977,bottom=.19,top=.745,wspace=.49)
    styles=[('o','black','CNN'),('s','white','MLP')]
    legend(fig,[handle(t,m,fc)for m,fc,t in styles],.995)
    for ax,title in [(a,'a   Lower voxel error and\n     higher contrast error'),(b,'b   Mean bias in each region')]:
        axes(ax,'x')
        ax.set_title(title,loc='left',pad=9,fontsize=9.7)
    counts=local['counts']
    for j,row in enumerate(counts):
        for i,(k,n) in enumerate(row):
            m,fc,_=styles[i]
            y=2-j+.158*(1-2*i)
            p=k/n;z=1.95996398454
            mid=(k+z*z/2)/(n+z*z)
            d=z*np.sqrt(n*p*(1-p)+z*z/4)/(n+z*z)
            a.errorbar(p*100,y,xerr=[[100*(p-mid+d)],[100*(mid+d-p)]],color='black',ls='none',lw=1.05,capsize=2.6,**marker(m,fc))
            a.text(82,y,f'{k}/{n}',va='center',ha='left',fontsize=8.4)
    a.set(yticks=[2,1,0],yticklabels=['Relative RMSE','RMSE in\nphysical units','Relative RMSE\n≥10 pixels\nper region'],xticks=[50,60,70,80],xlim=(49,93),ylim=(-.49,2.49))
    a.set_xlabel('Slices meeting both criteria (%)',labelpad=7)
    bias=local['bias']
    b.axvline(0,lw=.92,color='.36',zorder=1)
    b.axhline(1.5,color='.82',lw=.6)
    for j,row in enumerate(bias):
        for i,(mu,sd) in enumerate(row):
            m,fc,_=styles[i]
            b.errorbar(mu,3-j+.165*(1-2*i),xerr=sd,color='black',ls='none',lw=1.05,capsize=2.6,**marker(m,fc))
    b.set(yticks=[3,2,1,0],yticklabels=['Rim, before','Rim, after','Core, before','Core, after'],xticks=[-20,-10,0,10,20],xlim=(-21,22),ylim=(-.53,3.53))
    b.set_xlabel(r'$D^*$ bias ($10^{-3}$ mm$^2$/s)',labelpad=6)
    save(fig,2)
    # S1 Fig K. Each point represents one fit from S1 Table B.
    fig,axs=plt.subplots(1,2,figsize=(6.5,3.55),sharey=True)
    fig.subplots_adjust(left=.123,right=.976,bottom=.18,top=.763,wspace=.11)
    for j,(ax,early,repeat,before,orig) in enumerate([(ax, *row) for ax, row in zip(axs, local['gamma'], strict=True)]):
        axes(ax)
        ax.plot([2,5,10],early,color='.42',lw=1.15,label='Earlier sweep',**marker('o','white',5.5,'.3'))
        ax.plot([2,5,10],repeat,color='black',lw=1.2,label='Repeated sweep',**marker('s'))
        ax.plot(5,before,ls='',**marker('^','white',6.6),label='Seed before encoder')
        ax.plot(5,orig,ls='',**marker('D','black',5.1),label='Original fit')
        ax.set(xticks=[2,5,10],xlim=(1.35,10.65),ylim=(.073,.0975),yticks=np.arange(.075,.096,.005))
        ax.set_title(['a   CNN encoder','b   MLP encoder'][j],loc='left',pad=7)
        ax.set_xlabel('Tumor weight γ',labelpad=5)
    axs[0].set_ylabel('Mean total test rRMSE',labelpad=6)
    legend(fig,axs[0].get_legend_handles_labels()[0],.99,size=8.65)
    save(fig,5)
if 'times' in local:
    # S1 Fig C. Published times from S1 Table K, in seconds.
    fig,a=plt.subplots(figsize=(6.5,3.12))
    fig.subplots_adjust(left=.2,right=.98,bottom=.193,top=.855)
    a.set_xscale('log')
    axes(a,'x')
    for i,(cpu,gpu) in enumerate(local['times']):
        for j,val in enumerate([cpu,gpu]):
            if val is None:continue
            y=4-i+.158*(1-2*j)
            a.plot(val,y,ls='',**marker('o' if j==0 else 's','black' if j==0 else 'white'))
            txt=f'{val:g} s' if not j else f'{val*1000:.2f} ms'
            a.annotate(txt,(val,y),xytext=(-7 if i==0 else 7,0),ha='right' if i==0 else 'left',va='center',textcoords='offset points',fontsize=8.4)
    a.set(xlim=(.0008,360),ylim=(-.48,4.51),yticks=range(5),yticklabels=['Refined CNN','Refiner alone','CNN','MLP','NLLS'],xticks=[.001,.01,.1,1,10,100],xticklabels=['0.001','0.01','0.1','1','10','100'])
    a.set_xlabel('Time per slice (seconds, logarithmic scale)',labelpad=6)
    legend(fig,[handle('CPU','o'),handle('GPU','s','white')],.99)
    save(fig,'C')
fig,a=page(3.74)
label(.5,.94,r'64 rim pixels and 36 core pixels     $D^*$ in $10^{-3}$ mm$^2$/s',9.7)
for j,(name,rim,core) in enumerate([('Reference',30,10),('Estimate A',36,22),('Estimate B',20,10)]):
    mid=.176+.324*j
    label(mid,.846,name,10.8,True)
    sx=.226;sy=sx*6.5/3.74
    for ratio,fc in [(1,'.24'),(.6,'.91')]:
        a.add_patch(Rectangle((mid-sx*ratio/2,.59-sy*ratio/2),sx*ratio,sy*ratio,fc=fc))
    label(mid,.59+sy*.4,f'Rim   {rim}',9.5,True,color='white')
    label(mid,.59,f'Core   {core}',10,True)
    err=np.sqrt((64*((rim-30)/30)**2+36*((core-10)/10)**2)/100)
    rec=100*(rim-core)/20
    for i,t in enumerate([f'Rim minus core   {rim-core}',f'Recovery   {rec:.0f}%',f'Voxel rRMSE   {err:.3f}',f'Contrast error   {abs(rec-100):.0f} pp']):
        label(mid,.316-.077*i,t,9.25,i>=2)
save(fig,'E')
# S1 F to H. Layer widths and activations follow src/PIA.py.
for n,model,detail,head,bounds in [('F','Fully connected layers','32, 64, 128, 256, 512 units','512 units, then 1 output','Eq (2)'),('G','3 × 3 convolutions','64, 64, 128, 64 channels','1 × 1 convolution','Eq (3)')]:
    fig,a=page(2.55)
    for x,txt in [(.089,'Input'),(.354,'Shared layers'),(.691,'Separate heads'),(.925,'Bounds')]:label(x,.905,txt,9.5,True)
    box(.089,.47,.15,.29,'Eight\nsignals' if n=='F' else 'Eight\nchannels')
    box(.354,.47,.303,.44,model+'\n'+detail+'\nLeakyReLU','.94',8.55)
    arrow(.164,.47,.202,.47)
    a.plot([.506,.536],[.47,.47],lw=.9,c='.2')
    a.plot([.536,.536],[.19,.75],lw=.9,c='.2')
    for k,s in enumerate(['$f$','$D_t$','$D^*$']):
        y=.75-.28*k
        arrow(.536,y,.57,y)
        box(.691,y,.242,.18,head,size=8.45)
        arrow(.812,y,.863,y)
        box(.925,y,.124,.18,s,'.92',10)
    label(.925,.048,bounds,8.35)
    save(fig,n)
fig,a=page(3.52)
label(.183,.93,'Encoder',10,True)
label(.818,.93,'Decoder',10,True)
for i,(w,ch1,ch2) in enumerate([(200,64,64),(100,128,64),(50,256,128)]):
    y=.78-.202*i
    for x,ch in [(.183,ch1),(.818,ch2)]:
        box(x,y,.308,.13,f'{w} × {w}     {ch} channels','.95',8.9)
    arrow(.337,y,.664,y,'.45')
    label(.5,y+.043,'Skip connection',8.45,color='.28')
    if i!=2:
        arrow(.183,y-.065,.183,y-.202+.065)
        arrow(.818,y-.202+.065,.818,y-.065)
box(.5,.139,.434,.131,'Bottleneck    25 × 25     256 channels','.87',8.8,True)
a.plot([.183,.183],[.311,.139],c='.2',lw=.9)
arrow(.183,.139,.283,.139)
a.plot([.717,.818],[.139,.139],c='.2',lw=.9)
arrow(.818,.139,.818,.311)
save(fig,'H')
if not args.results:
    print('Provide --results to generate S1 Figs A, B, D, I, J and L.')
    raise SystemExit(0)
def load(name):return json.loads((args.results/(name+'.json')).read_text())
x=load('evaluation_detailed');nlls=load('nlls_subset_results');o=load('ood_evaluation')
models=[('cnn','CNN','o','white'),('cnn_ref','Refined CNN','o','black'),('mlp','MLP','s','white'),('mlp_ref','Refined MLP','s','black'),('nlls','NLLS','x','black')]
sig=x['noise_levels'][-7:]
ticks=[str(round(1/z)) for z in sig]
def values(k,q):
    entry=(nlls['nlls'] if k=='nlls' else x['methods'][k])[q]
    xx=np.array([sig.index(z) for z in nlls['noise_levels']]) if k=='nlls' else np.arange(7)
    mu,sd=[np.array(entry[item][-7:])for item in ['mean','std']]
    return xx,mu,sd
for n,score,lab,top in [(3,'composite_total','Total',1.7),(4,'composite_tumor','Tumor',1.02)]:
    fig,axs=plt.subplots(1,2,figsize=(6.5,3.56),sharey=True)
    fig.subplots_adjust(left=.098,right=.979,bottom=.19,top=.751,wspace=.11)
    for j,ax in enumerate(axs):
        axes(ax)
        for i,(k,t,m,fc) in enumerate([*models[2*j:2*j+2],models[4]]):
            xx,mu,sd=values(k,score)
            col=['.36','black','.22'][i]
            ax.errorbar(xx+(i-1)*.092,mu,yerr=sd,color=col,ls='-' if i!=2 else 'none',lw=1.03,elinewidth=.75,capsize=1.7,**marker(['o','o','x'][i],fc,4.4 if i<2 else 5.4,col))
        ax.set(xticks=range(7),xticklabels=ticks,xlim=(-.4,6.35),ylim=(-.016,top))
        ax.set_title(['a   CNN','b   MLP'][j],loc='left',pad=7)
        ax.set_xlabel('Nominal SNR',labelpad=6)
    axs[0].set_ylabel(lab+' composite rRMSE',labelpad=6)
    legend(fig,[handle('Before refinement','o','white','.36',True),handle('After refinement','o','black','black',True),handle('NLLS','x','black','.22')],.985)
    save(fig,n)
fig=plt.figure(figsize=(6.5,4.58))
axs=[fig.add_axes(v) for v in [(.092,.565,.386,.245),(.586,.565,.389,.245),(.092,.109,.883,.263)]]
legend(fig,[handle(t,m,fc) for k,t,m,fc in models],.99,size=8.6)
for j,ax in enumerate(axs):
    axes(ax)
    labels=[['Base','Necrotic','Vascular','Mixed'],['$f$','$f$′',r'$D_t$',r'$D_t$′'],['$f$',r'$D_t$',r'$D^*$']][j]
    for i,(k,t,m,fc) in enumerate(models):
        if j==0:vv=[o['conditions'][d][k]['composite_tumor'] for d in ['id','ood_necrotic','ood_hypervascular','ood_heterogeneous']]
        elif j==1:vv=[o['conditions'][d][k][p+'_nontumor'] for p in ['f','Dt'] for d in ['id','ood_background']]
        else:vv=[o['heterogeneous_rim_core'][k][p]['contrast_recovery_ratio'] for p in ['f','Dt','Dstar']]
        mu,sd=[np.array([r[q] for r in vv])*(100 if j==2 else 1) for q in ['mean','std']]
        ax.errorbar(np.arange(len(labels))+(i-2)*.156,mu,yerr=sd,color='black',lw=.77,ls='none',capsize=1.36 if j<2 else 2.4,**marker(m,fc,3.6 if j<2 else 4.6))
    ax.set(xlim=(-.53,len(labels)-.48),xticks=range(len(labels)),xticklabels=labels)
    ax.tick_params(axis='x',labelsize=8 if j==0 else 9,pad=5)
    ax.set_title(['a   Tumor rRMSE','b   Error outside the tumor','c   Recovery of contrast between rim and core (%)'][j],loc='left',pad=7,fontsize=9.6)
    if j==2:ax.axhline(100,color='.38',lw=.85,zorder=1)
save(fig,6)
# S1 A and B. Four networks, summaries across 200 unmodified test slices.
fig,axs=plt.subplots(1,3,figsize=(6.5,2.72))
fig.subplots_adjust(left=.07,right=.979,bottom=.214,top=.698,wspace=.37)
legend(fig,[handle(t,m,fc) for k,t,m,fc in models[:4]],.99,size=8.75)
for j,(ax,score,title) in enumerate(zip(axs,['f_tumor','Dt_tumor','Dstar_tumor'],['a   $f$','b   $D_t$','c   $D^*$'])):
    axes(ax)
    for i,(k,t,m,fc) in enumerate(models[:4]):
        xx,mu,sd=values(k,score)
        ax.errorbar(xx+(i-1.5)*.177,mu,yerr=sd,ls='none',color='black',lw=.64,capsize=0,**marker(m,fc,3.1))
    ax.set(xticks=range(7),xticklabels=ticks,xlim=(-.6,6.58))
    ax.set_title(title,pad=7,loc='left')
    ax.locator_params(axis='y',nbins=5)
    ax.tick_params(labelsize=8)
fig.text(.515,.04,'Nominal SNR',ha='center',fontsize=9)
save(fig,'A')
fig,axs=plt.subplots(1,4,figsize=(6.5,2.07),sharey=True)
fig.subplots_adjust(left=.151,right=.971,bottom=.29,top=.78,wspace=.27)
for j,(sigma,ax) in enumerate(zip([.02,.05,.1,.2],axs)):
    axes(ax,'x')
    ax.set_title(f'{chr(97+j)}   SNR {int(1/sigma)}',fontsize=9.35,pad=7)
    for i,(k,l,m,fc) in enumerate(models[:4]):
        v=x['methods'][k]['composite_total']['per_patient'][x['noise_levels'].index(sigma)]
        assert len(v)==200
        lo,med,hi=np.percentile(v,[25,50,75])
        ax.errorbar(med,3-i,xerr=[[med-lo],[hi-med]],color='black',ls='',capsize=2.35,lw=1,**marker(m,fc,4.6))
    ax.set(ylim=(-.49,3.49),yticks=range(4),yticklabels=[r[1]for r in models[:4]][::-1],xlim=(0,[.7,.8,1.,1.5][j]))
    ax.locator_params(axis='x',nbins=3)
    ax.tick_params(axis='x',labelsize=8)
fig.text(.554,.025,'Total composite rRMSE',ha='center',fontsize=9.3)
save(fig,'B')
# Fig D. Use the printed precision to identify tied means.
fig,a=page(2.4)
cx=[.02,.301,.494,.686,.89]
for x0,t in zip(cx,['Method','$f$','$D_t$','$D^*$','Composite']):
    label(x0,.87,t,9.8,True,'left' if x0<.1 else 'center')
rows=[models[i] for i in [4,2,0,3,1]]
for j,q in enumerate(['f_tumor','Dt_tumor','Dstar_tumor','composite_tumor']):
    stats=[]
    for i,(k,t,m,fc) in enumerate(rows):
        xx,mu,sd=values(k,q)
        idx=xx.tolist().index(sig.index(.1))
        stats.append((f'{mu[idx]:.3f}',f'{sd[idx]:.3f}'))
    best=min(k[0] for k in stats)
    for i,(mu,sd) in enumerate(stats):
        if j==0:label(cx[0],.708-.14*i,rows[i][1],9.25,False,'left')
        label(cx[j+1],.708-.14*i,mu+' ± '+sd,8.85,mu==best)
for y,lw in [(.961,1),(.788,.65),(.064,1)]:a.plot([.012,.993],[y]*2,lw=lw,color='black')
save(fig,'D')
