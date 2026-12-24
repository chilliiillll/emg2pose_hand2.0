from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.ticker import FormatStrFormatter
p = Path(__file__).resolve().parent
z = np.load(p/'thumb_event_data.npz')
t=z['t']; raw_t=z['raw_t']
def edges(ts):
    return np.r_[ts[0]-(ts[1]-ts[0])/2,(ts[:-1]+ts[1:])/2,ts[-1]+(ts[-1]-ts[-2])/2]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlecolor':'#193040','axes.labelcolor':'#334953','axes.edgecolor':'#b4c4c8','pdf.fonttype':42})
fig=plt.figure(figsize=(11.5,10.8),facecolor='#ffffff')
gs=fig.add_gridspec(4,2,width_ratios=(30,.65),height_ratios=(1.3,1.25,1.25,1.7),left=.105,right=.92,top=.884,bottom=.11,wspace=.03,hspace=.43)
axs=[]
for i in range(4):
    ax=fig.add_subplot(gs[i,0],sharex=axs[0] if axs else None)
    ax.spines[['top','right']].set_visible(False);axs.append(ax)
fig.text(.105,.955,'Thumb extension at 0.50 s',weight='bold',fontsize=22,color='#193040')
fig.text(.105,.924,'Session 01  /  right hand  /  segment 3  /  time from first output frame',fontsize=10,color='#526775')
def heat(ax,xx,arr,**kwargs):
    return ax.pcolormesh(edges(xx),np.arange(arr.shape[1]+1)-.5,arr.T,rasterized=True,shading='flat',**kwargs)
# Signed raw signal. A symmetric logarithmic colour scale retains isolated spikes.
limit=int(np.ceil(np.abs(z['emg']).max()/100)*100)
im=heat(axs[0],raw_t,z['emg'],cmap='RdBu_r',norm=SymLogNorm(linthresh=15,vmin=-limit,vmax=limit))
cb=fig.colorbar(im,cax=fig.add_subplot(gs[0,1]),ticks=[-1000,-100,0,100,1000])
cb.ax.yaxis.set_major_formatter(FormatStrFormatter('%g'));cb.ax.tick_params(labelsize=8)
axs[0].set_title('Wrist EMG  ·  16 raw channels at 2 kHz',loc='left',fontweight='bold',fontsize=12)
axs[0].set_yticks([0,3,7,11,15]);axs[0].set_ylabel('Electrode');axs[0].invert_yaxis()
for i,model,title in [(1,'b','B  ·  epoch 48'),(2,'cnn','CNN + GRU  ·  epoch 100')]:
    ax=axs[i]
    im=heat(ax,t,z[model+'_drives'],cmap='viridis',vmin=0,vmax=1)
    fig.colorbar(im,cax=fig.add_subplot(gs[i,1]),ticks=[0,.5,1]).ax.tick_params(labelsize=8)
    ax.set_title(title+'  /  40 virtual control outputs at 100 Hz',loc='left',fontweight='bold',fontsize=12)
    ax.set_yticks([0,9,19,29,39]);ax.set_ylabel('Control');ax.invert_yaxis()
ax=axs[-1]
for k,lab,c,ls in [('target','Measured angle','#243342','-'),('b','B prediction','#007d80','-'),('cnn','CNN + GRU prediction','#d0761b','--')]:
    yy=z[k+'_deg'][:,3];ax.plot(t,yy,label=lab,color=c,lw=2.1,ls=ls,zorder=3)
    mid=abs(t-.5).argmin();ax.scatter(t[mid],yy[mid],s=22,color=c,edgecolor='white',linewidth=.6,zorder=6)
ax.set_title('Thumb IP joint  ·  flexion / extension',loc='left',fontweight='bold',fontsize=12)
ax.legend(loc='upper right',frameon=False,fontsize=9,ncol=1)
ax.set_ylabel('Angle (degrees)');ax.set_xlabel('Time since segment start (s)')
ax.grid(axis='y',color='#e1e7eb')
ax.set_xticks(np.arange(0,1.21,.10));ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
for i,a in enumerate(axs):
    a.set_xlim(0,1.20);a.axvline(.50,color='#e13b71',lw=1.4,ls=(0,(3,2)),zorder=5)
    if i<3:a.tick_params(labelbottom=False)
fig.text(.105,.055,'All panels use recorded timestamps. EMG colour is signed, symmetric log, in source units. Control indices are model-specific.',fontsize=9,color='#526775')
fig.text(.105,.033,'Each control vector uses the preceding 400 EMG samples through its timestamp and drives the GRU pose one frame (~10 ms) later.',fontsize=9,color='#526775')
for ext in ('png','pdf'):
    fig.savefig(p/('thumb_event_aligned.'+ext),dpi=175)
