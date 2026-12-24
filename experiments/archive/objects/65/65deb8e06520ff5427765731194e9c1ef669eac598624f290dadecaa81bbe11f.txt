from pathlib import Path
import base64
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
D=Path(__file__).resolve().parent
sessions=sorted((D/'predictions').glob('session*.npz'))
assert sessions
colors={'target':'#222a32','cnn':'#d77920','b':'#007c86'}
labels={'target':'Measured target','cnn':'CNN + GRU','b':'B + GRU'}
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#354453','axes.edgecolor':'#bcc7cc','axes.titlecolor':'#182d38','figure.facecolor':'white','font.size':10})
series=[]
sum_error={k:np.zeros(20) for k in ('cnn','b')}
count=0
def pack(array,dtype):
    return base64.b64encode(np.ascontiguousarray(array,dtype=dtype).tobytes()).decode()
for path in sessions:
    with np.load(path,allow_pickle=False) as z:
        ts=z['timestamps']
        ref=z['target']
        score=~z['initialized']
        keys=['target','cnn','b']
        names=[str(x) for x in z['joint_names'].tolist()]
        for k in sum_error:
            sum_error[k]+=np.abs(np.rad2deg(z[k][score].astype('float64')-ref[score])).sum(axis=0)
        count+=int(score.sum())
        runs=np.split(np.arange(len(ts)),np.where(np.diff(z['run_id'])!=0)[0]+1)
        item={'name':str(z['filename'].item()),'group':str(z['generalization'].item()),'runs':[[int(a[0]),int(a[-1])+1] for a in runs],
              'time':pack(ts-ts[0],'<f4')}
        for k in keys:
            item[k]=pack(np.rad2deg(z[k]),'<f4')
        item['act']=pack(np.rint(np.clip(z['b_drives'],0,1)*255),'u1')
        series.append(item)
        if path!=sessions[0]: continue
        run=max(runs,key=len)
        shown=run[ts[run]-ts[run[0]]<=8.000001]
        t=ts[shown]-ts[shown[0]]
        joints=[3,6,10,14,18]
        fig,axs=plt.subplots(5,1,figsize=(10.7,8.4),sharex=True)
        fig.subplots_adjust(left=.14,right=.97,top=.84,bottom=.09,hspace=.31)
        fig.text(.05,.945,'How closely does each model follow the hand?',fontsize=20,weight='bold')
        fig.text(.05,.905,'Validation session 01  |  First 8 s or available duration of its longest valid segment',fontsize=10,color='#536471')
        for ax,j in zip(axs,joints):
            for k in keys:
                ax.plot(t,np.rad2deg(z[k][shown,j]),color=colors[k],label=labels[k],lw=1.8 if k=='target' else 1.5,ls='--' if k=='cnn' else '-',alpha=.90)
            ax.set_ylabel(names[j].replace('_FE','').replace('_','\n')+' (°)',fontsize=8)
            ax.grid(axis='y',alpha=.2)
            ax.set_xlim(0,max(t[-1],.01));ax.yaxis.set_major_locator(MaxNLocator(4))
        axs[0].legend(ncol=3,frameon=False,loc='lower left',bbox_to_anchor=(0,.99),fontsize=9)
        axs[-1].set_xlabel('Time since segment start (s)')
        fig.savefig(D/'angle_traces.png',dpi=170);plt.close(fig)
# Paired joint-level differences
cnn,b=[sum_error[k]/count for k in ('cnn','b')]
delta=b-cnn
fig,ax=plt.subplots(figsize=(9,7.9))
y=np.arange(20)
ax.barh(y,delta,color=['#007c86' if x<0 else '#d77920' for x in delta],height=.58)
ax.axvline(0,color='#263844',lw=.9)
ax.set_yticks(y,labels=[n.replace('_',' ') for n in names],fontsize=8)
ax.invert_yaxis();ax.set_xlabel('B MAE minus CNN MAE (degrees)');ax.grid(axis='x',alpha=.18)
fig.subplots_adjust(left=.23,right=.95,top=.86,bottom=.10)
fig.text(.06,.946,'Where does B gain or lose accuracy?',weight='bold',fontsize=20)
fig.text(.06,.900,f'{len(series)} paired validation sessions  |  {count:,} scored frames  |  Negative values favor B',fontsize=10)
fig.savefig(D/'joint_errors.png',dpi=160);plt.close(fig)
payload=json.dumps({'joints':names,'sessions':series},separators=(',',':'),ensure_ascii=False)
page=(D/'viewer_template.html').read_text()
(D/'model_explorer.html').write_text(page.replace('/*RECORDS*/null',payload))
print('N',count,'best/worst B-CNN',[(names[i],round(delta[i],2)) for i in [int(delta.argmin()),int(delta.argmax())]],'Pooled', cnn.mean(),b.mean(),'Explorer MB',(D/'model_explorer.html').stat().st_size/1e6)
