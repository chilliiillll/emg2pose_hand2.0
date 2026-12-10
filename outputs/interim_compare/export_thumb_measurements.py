from pathlib import Path
import numpy as np
import h5py
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.ticker import FormatStrFormatter
p=Path(__file__).resolve().parent
out=p/'thumb_measurements'
out.mkdir(exist_ok=True)
z=np.load(p/'thumb_event_data.npz')
with h5py.File(Path('/root/host-share/mzy/emg2pose_data')/(str(z['session'])+'.hdf5'),'r') as h:
    d=h['emg2pose/timeseries']
    i,=np.flatnonzero(d['time'][:]==z['timestamp_origin'])
    data=d[i:i+len(z['raw_t'])]
    print('attrs',list(d.attrs.keys()))
emg=data['emg']
ts=data['time'];t=ts-ts[0];angles=np.rad2deg(data['joint_angles'][:,:4].astype(float))
np.testing.assert_array_equal(ts,z['raw_timestamp']);np.testing.assert_array_equal(emg,z['emg'])
np.testing.assert_allclose(angles[::20],z['target_deg'],atol=1e-5)
def write(name,fields,signals):
    a=np.column_stack((t,ts,signals))
    with (out/name).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['time_s','recording_timestamp_s',*fields]);w.writerows(a)
    np.testing.assert_array_equal(np.loadtxt(out/name,delimiter=',',skiprows=1),a)
write('raw_wrist_emg.csv',[f'emg_{j:02d}' for j in range(16)],emg)
write('measured_thumb_angles.csv',[str(j)+'_deg' for j in z['joints']],angles)
# Show the two electrodes with the largest whole-segment RMS (zero-based indexing).
rms=np.sqrt(np.mean(emg.astype(float)**2,axis=0))
ch=np.argsort(-rms)[:2]
fig,ax=plt.subplots(3,1,sharex=True,figsize=(11,8.3),gridspec_kw={'height_ratios':[1.1,1,1.1]})
fig.subplots_adjust(left=.11,right=.86,top=.86,bottom=.14,hspace=.43)
fig.text(.11,.943,'Wrist EMG during a right-thumb extension',fontsize=21,weight='bold',color='#193341')
fig.text(.11,.898,'Session 01  /  segment 3  /  original HDF5 samples aligned by acquisition timestamp',fontsize=10,color='#526372')
bound=np.ceil(np.abs(emg).max()/100)*100
edges=np.r_[t[0]-(t[1]-t[0])/2,(t[1:]+t[:-1])/2,t[-1]+(t[-1]-t[-2])/2]
im=ax[0].pcolormesh(edges,np.arange(17)-.5,emg.T,cmap='RdBu_r',norm=SymLogNorm(15,vmin=-bound,vmax=bound),rasterized=True)
ax[0].invert_yaxis();ax[0].set_yticks([0,4,8,12,15]);ax[0].set_ylabel('Electrode ID')
ax[0].set_title('All 16 raw EMG channels',loc='left',fontweight='bold',fontsize=12)
cax=ax[0].inset_axes([1.018,.04,.016,.92])
cb=fig.colorbar(im,cax=cax,ticks=[-1000,-100,0,100,1000]);cb.ax.yaxis.set_major_formatter(FormatStrFormatter('%g'));cb.ax.tick_params(labelsize=8)
for j,color in zip(ch,['#006c83','#c57219']):
    ax[1].plot(t,emg[:,j],label=f'Ch {j}',color=color,lw=.9)
ax[1].set_ylabel('Source units');ax[1].legend(loc='upper right',frameon=False,ncol=2)
ax[1].set_title('Raw waveforms  /  two highest-RMS channels in this segment',loc='left',fontweight='bold',fontsize=12)
ax[2].plot(t,angles[:,3],color='#273852',lw=2.1)
ax[2].set_title('Measured thumb IP joint angle',loc='left',fontweight='bold',fontsize=12)
ax[2].set_ylabel('Degrees');ax[2].set_xlabel('Time from segment anchor (s)')
for sec in (.40,.50,.60):
    j=np.argmin(np.abs(t-sec));ax[2].plot(t[j],angles[j,3],'o',ms=4,color='#273852')
    ax[2].annotate(f'{angles[j,3]:.1f}°',(t[j],angles[j,3]),xytext=(8,7),textcoords='offset points',fontsize=10)
for a in ax:
    a.set_xlim(0,1.2);a.axvline(.5,color='#bd245e',ls='--',lw=1.25,zorder=5)
    a.spines[['top','right']].set_visible(False)
ax[2].set_xticks(np.arange(0,1.21,.1));ax[2].grid(axis='y',alpha=.2)
fig.text(.11,.05,'Pink guide: 0.50 s. EMG heatmap uses a signed log scale around a linear center; raw traces retain their original amplitude.',fontsize=9,color='#526372')
for ext in ['png','pdf']:fig.savefig(out/f'thumb_emg_vs_angle.{ext}',dpi=180)
for j in ch:
 k=np.argmax(np.abs(emg[:,j]));print('peak',j,t[k],emg[k,j])
print('verified',len(ts),'original rows',ch)
