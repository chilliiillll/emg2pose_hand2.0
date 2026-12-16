"""Align the saved epoch-48 B control and angle outputs with the measured signals."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.ticker import FormatStrFormatter
base=Path(__file__).resolve().parent
out=base/'thumb_measurements'
z=np.load(base/'thumb_event_data.npz',allow_pickle=False)
frame=z['t'];raw=z['raw_t'];emg=z['emg'];drive=z['b_drives']
angles=np.genfromtxt(out/'measured_thumb_angles.csv',delimiter=',',names=True)
np.testing.assert_array_equal(raw,angles['time_s'])
assert z['joints'][3]=='THUMB_IP_FE'
ip=angles['THUMB_IP_FE_deg']; pred=z['b_deg'][:,3]
np.testing.assert_allclose(ip[::20],z['target_deg'][:,3])
assert drive.shape==(len(frame),40) and np.all((drive>=0)&(drive<=1))
peaks=[np.argmax(np.abs(emg[:,j])) for j in (9,10)]
times=raw[peaks]
def center_edges(x):
    return np.r_[x[0]-(x[1]-x[0])/2,(x[:-1]+x[1:])/2,x[-1]+(x[-1]-x[-2])/2]
matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#aab9c0','axes.labelcolor':'#31444b','pdf.fonttype':42})
fig=plt.figure(figsize=(14.7,10.8),facecolor='white')
grid=fig.add_gridspec(4,2,left=.09,right=.91,top=.84,bottom=.12,wspace=.105,hspace=.32,width_ratios=[.96,1.22],height_ratios=[.82,.84,1.35,1.22])
titles=['Raw wrist EMG / 16 electrodes','Raw EMG waveforms / electrodes 9 and 10','B virtual control outputs / 40 channels','Thumb IP flexion / extension']
pcols=['#026f87','#bd6204']; guide_color='#b0215c'
fig.text(.09,.965,'From two EMG peaks to the predicted thumb angle',fontsize=22,weight='bold',color='#15333f')
fig.text(.09,.924,'Session 01, right hand   /   segment 3   /   Transformer B, epoch 48   /   native recording time',fontsize=11,color='#51676e')
for col,(x0,x1) in enumerate([(0,1.2),(.32,.60)]):
    axes=[]
    for row in range(4):
        ax=fig.add_subplot(grid[row,col],sharex=axes[0] if axes else None);axes.append(ax)
        ax.spines[['top','right']].set_visible(False)
        if row==0:
            img=ax.pcolormesh(center_edges(raw),np.arange(17)-.5,emg.T,cmap='RdBu_r',norm=SymLogNorm(15,vmin=-1400,vmax=1400),rasterized=True)
            ax.set_ylim(15.5,-.5);ax.set_yticks([0,4,8,12,15])
            if col:
                cb=fig.colorbar(img,cax=ax.inset_axes([1.02,.03,.021,.94]),ticks=[-1000,-100,0,100,1000])
                cb.ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
        if row==1:
            for j,clr,idx in zip([9,10],pcols,peaks):
                ax.plot(raw,emg[:,j],lw=1.0,color=clr,label=f'Ch {j}')
                ax.scatter(raw[idx],emg[idx,j],s=19,facecolor=clr,edgecolor='white',lw=.6,zorder=6)
            if not col:ax.legend(loc='upper right',ncol=2,frameon=False,fontsize=9)
        if row==2:
            # Hold each discrete output from its EMG endpoint to the next frame.
            img=ax.pcolormesh(np.r_[frame,frame[-1]+np.median(np.diff(frame))],np.arange(41)-.5,drive.T,cmap='viridis',vmin=0,vmax=1,rasterized=True)
            ax.set_ylim(39.5,-.5);ax.set_yticks([0,10,20,30,39])
            if col:fig.colorbar(img,cax=ax.inset_axes([1.02,.04,.021,.92]),ticks=[0,.5,1])
        if row==3:
            ax.plot(raw,ip,color='#233240',lw=2.0,label='Measured IP angle')
            ax.plot(frame,pred,color='#b14d10',ls='--',lw=2.0,label='B prediction')
            ax.set_ylim(-8,49)
            if not col:ax.legend(frameon=False,fontsize=9,loc='lower right')
            if col:
                for yy,clr in [(z['target_deg'][:,3],'#233240'),(pred,'#b14d10')]:
                    j=np.argmin(abs(frame-.50));ax.scatter(frame[j],yy[j],color=clr,s=22,zorder=6)
                    ax.annotate(f'{yy[j]:.1f}°',(frame[j],yy[j]),xytext=(5,7),textcoords='offset points',color=clr,fontsize=10,weight='bold')
            ax.grid(axis='y',color='#e2e8eb',lw=.7)
            ax.set_xlabel('Time from segment anchor (s)')
        for k,tt in enumerate(times):
            ax.axvline(tt,color=guide_color,lw=1.2,ls='--' if k==0 else ':',zorder=4)
            if row==0 and col:ax.text(tt,1.035,f'P{k+1}  {tt:.3f} s',transform=ax.get_xaxis_transform(),ha='center',fontsize=9,color=guide_color)
        if not col:
            ax.set_ylabel(['Electrode ID','Source units','Control ID','Degrees'][row])
            ax.set_title(titles[row],loc='left',fontsize=10.5,weight='bold',pad=6)
        if row<3: ax.tick_params(labelbottom=False)
        ax.set_xlim(x0,x1)
    axes[-1].set_xticks(np.arange(x0,x1+.0001,.20 if col==0 else .04))
    xx=axes[0].get_position().x0
    fig.text(xx,.875,'FULL RECORDING EXCERPT' if col==0 else 'DETAIL   /   0.32–0.60 s',fontsize=11,color='#16576a',weight='bold')
fig.text(.09,.061,'Peak guides mark the raw samples. Drive k uses the 200 ms of EMG ending at its timestamp and contributes to the angle one frame (~10 ms) later.',fontsize=10,color='#465e68')
fig.text(.09,.034,'EMG heatmap: signed symmetric-log colour in original units. Controls: unshifted encoder output, 0–1. Angle: flexion decreases as the IP joint extends.',fontsize=9,color='#465e68')
for ext in ['png','pdf']: fig.savefig(out/f'thumb_emg_B_response.{ext}',dpi=170)
