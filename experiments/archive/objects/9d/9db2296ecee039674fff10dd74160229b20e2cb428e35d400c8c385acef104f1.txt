from pathlib import Path
import csv,json,subprocess
from functools import lru_cache
import numpy as np
import torch
import imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
from emg2pose_hand.evaluation import predict_session
from emg2pose_hand.training import HandModule
from emg2pose_hand.constants import JOINT_NAMES

out=Path(__file__).resolve().parent
runs=[out.parent.with_name('b_gru1'),out.parent]
data=Path('/root/host-share/mzy/emg2pose_data')
with (data/'metadata.csv').open() as f:
    recordings=[r for r in csv.DictReader(f) if r['split']=='test']
models=[HandModule.load_from_checkpoint(str(r/'checkpoints/best.ckpt'),map_location='cpu').eval() for r in runs]
torch.set_num_threads(2)
cols=['#364151','#187d8b','#be5d21']
W,H=1200,624
fontdir=Path('/usr/share/fonts/truetype/dejavu')
@lru_cache(None)
def font(size,bold=False):
    return ImageFont.truetype(str(fontdir/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),size)
def label(d,x,y,text,size=18,color='#273443',bold=False):
    d.text((x,y),text,font=font(size,bold),fill=color)
def hand(d,q,cx,ink):
    bases=np.array([[-.027,.046,0],[-.009,.053,0],[.010,.048,0],[.027,.038,0]])
    lens=[[.043,.026,.018],[.047,.030,.020],[.044,.028,.019],[.035,.022,.017]]
    def xy(p): return (round(cx+1350*(p[0]+.54*p[2])),round(372-1320*(.90*p[1]-.38*p[2])))
    palm=[[-.027,0,0],[-.033,.030,0],*bases,[.030,0,0]]
    poly=list(map(xy,palm))
    d.polygon(poly,fill='#e4e9e9',outline=ink,width=2)
    for i in range(5):
        if i==4: start=[-.025,.012,0]; yaw=-.95+q[1]; flex=np.cumsum([q[0],q[2],q[3]]); ll=[.035,.027,.022]
        else: start=bases[i]; k=4+4*i; yaw=q[k];flex=np.cumsum(q[k+1:k+4]);ll=lens[i]
        pts=[np.array(start)]
        for length,angle in zip(ll,flex):
            pts.append(pts[-1]+length*np.array([np.sin(yaw)*np.cos(angle),np.cos(yaw)*np.cos(angle),-np.sin(angle)]))
        line=list(map(xy,pts))
        d.line(line,fill=ink,width=5)
        for x,y in line: d.ellipse((x-3,y-3,x+3,y+3),fill=ink)

fps=25
cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-crf','19','-movflags','+faststart',str(out/'B-vs-BC.mp4')]
manifest=[]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as vid:
    for number,group in enumerate(('user','stage','user_stage'),1):
        for row in (r for r in recordings if r['generalization']==group):
            file=data/(row['filename']+'.hdf5')
            pred=predict_session(models[0].model,file,models[0].stats)
            if pred is None: continue
            t=pred['timestamps']
            valid=np.flatnonzero(pred['initialized'])
            candidates=[]
            for left,right in zip(valid,np.r_[valid[1:],len(t)]):
                for i in range(left,right-600,100):
                    if np.isclose(t[i+600]-t[i],6.,atol=.05):
                        candidates.append((float(np.abs(np.diff(pred['target'][i:i+601],axis=0)).mean()),i))
            if candidates: break
        else: raise ValueError(group)
        _,i=max(candidates)
        alt=predict_session(models[1].model,file,models[1].stats)
        assert all(np.array_equal(pred[k],alt[k]) for k in ('target','timestamps','initialized'))
        idx=np.arange(i,i+600)
        poses=np.stack([pred['target'][idx],pred['angles'][idx],alt['angles'][idx]])
        score=~pred['initialized'][idx]
        mae=np.rad2deg(np.abs(poses[1:,score]-poses[0,score])).mean(axis=(1,2))
        joint=int(np.ptp(poses[0],axis=0).argmax())
        curves=np.rad2deg(poses[:,:,joint])
        t=t[idx]-t[i]
        low=np.floor(curves.min()/15)*15
        high=max(low+15,np.ceil(curves.max()/15)*15)
        manifest.append(dict(group=group,session=row['filename'],start_timestamp=float(pred['timestamps'][i]),frames=len(idx),joint=JOINT_NAMES[joint],B_mae_deg=float(mae[0]),BC_mae_deg=float(mae[1])))
        base=Image.new('RGB',(W,H),'#f6f7f4')
        d=ImageDraw.Draw(base)
        label(d,36,20,"Hand tracking   /   B vs B+C",30,bold=True)
        label(d,38,65,f"Test clip {number} of 3    |    Split: {group}    |    Stateful rollout    |    1× playback",18)
        panels=[(30,201),(422,598),(815,994)]
        for k,(start,cx) in enumerate(panels):
            d.rounded_rectangle((start,109,start+355,390),radius=14,fill='white',outline='#cfd6d5')
            label(d,start+16,123,['Ground truth','B','B+C'][k],22,cols[k],True)
            if k: label(d,start+16,156,f'Clip MAE   {mae[k-1]:.2f}°',16)
        label(d,35,407,f"{JOINT_NAMES[joint]}   /   angle in degrees",19,bold=True)
        x0,x1,y0,y1=90,1152,459,560
        def pt(time,ang): return (int(x0+(x1-x0)*time/6),int(y1-(y1-y0)*(ang-low)/(high-low)))
        for y in [low,(low+high)/2,high]:
            py=pt(0,y)[1];d.line((x0,py,x1,py),fill='#d2d8d7');label(d,31,py-9,f'{y:.0f}°',14)
        for k,c in enumerate(cols):
            d.line([pt(float(t[a]),float(curves[k,a])) for a in range(0,600,2)],fill=c,width=3)
        label(d,35,585,"Schematic hand geometry   /   MAE across 20 joints   /   Six seconds from one continuous recording",16)
        for f in range(fps*6):
            tm=f/fps; a=min(599,np.searchsorted(t,tm)); im=base.copy(); d=ImageDraw.Draw(im)
            for k,(_,cx) in enumerate(panels): hand(d,poses[k,a],cx,cols[k])
            x,_=pt(tm,low); d.line((x,y0-2,x,y1+2),fill='#222222',width=2)
            label(d,985,27,f'{tm:04.2f} / 6.00 s',19)
            if number==1 and f==75: im.save(out/'preview.png')
            vid.stdin.write(im.tobytes())
        print(manifest[-1],flush=True)
    vid.stdin.close()
    if vid.wait(): raise RuntimeError('video encoding failed')
(out/'clips.json').write_text(json.dumps(manifest,indent=2))
