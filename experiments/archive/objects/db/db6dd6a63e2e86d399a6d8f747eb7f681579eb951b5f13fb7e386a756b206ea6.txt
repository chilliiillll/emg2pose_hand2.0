import sys
sys.path.insert(0,'P6/upstream')
import torch as t
import pandas as pd
from p6_stats import read,p,models
from emg2pose.constants import LANDMARKS
from emg2pose.kinematics import TorchHandModel,load_default_hand_model,forward_kinematics
hand=TorchHandModel(load_default_hand_model()).cuda()
tips=[lm.index for lm in LANDMARKS if 'fingertip' in lm.groups]
assert len(tips)==5
def fk(q):
    return forward_kinematics(q.transpose(1,2),hand)[:,:,tips]
def masked(x,m):
    return (x*m).sum((1,2))/m.sum((1,2))
@t.inference_mode()
def run():
    frames=[]
    for i in range(1,1245):
        a,b=read(0,i),read(1,i)
        y=a['truth'].cuda()[:,::2]
        xyz=fk(y)
        seq=[]
        for name in models[:-1]:
            pred=(a if name=='official' else b)[name][0].cuda()
            z=t.nn.functional.interpolate(pred.transpose(1,2),10000,mode='linear',align_corners=False)
            seq.append(z[:,:,::40].transpose(1,2))
        positions=fk(t.cat(seq)).chunk(len(seq))
        for k,z,x in zip(models,seq,positions):
            df=pd.DataFrame(a['meta'])
            d=(z-y).rad2deg()
            metrics={'tips':(xyz-x).norm(dim=-1).mean((1,2))}
            for n,key in enumerate(('vel','acc','jerk'),1):
                metrics[key]=d.diff(n=n,dim=1).abs().mean((1,2))*50**n
            # Nonoverlapping 200ms bins. Positive MCP flexion follows dataset sign.
            j=[2,5,9,13,17]
            w=y[:,:,j].rad2deg().reshape(len(y),25,10,5)
            e=d[:,:,j].reshape(len(y),25,10,5)
            delta=w[:,:,9]-w[:,:,0]
            for key,sign in [('pos',1),('neg',-1)]:
                fast=sign*delta>=15
                metrics[key+'_err']=masked(e[:,:,9].abs(),fast)
                metrics[key+'_recovery']=masked((e[:,:,9].abs()<=5).float(),fast)
            static=w.amax(2)-w.amin(2)<=1
            metrics['static']=masked(e.abs().mean(2),static)
            metrics['drift']=masked((e[:,:,9]-e[:,:,0]).abs(),static)
            df[list(metrics)]=t.stack(list(metrics.values()),1).cpu().numpy()
            df['model']=k
            frames.append(df)
        if i%100==0 or i==1:print(i,frames[-1].tips.mean())
    df=pd.concat(frames)
    df=pd.concat([df,df[df.model=='GLMD'].assign(model='V2')])
    users=df.groupby(['generalization','model','user']).mean(numeric_only=True)
    means=users.groupby(level=[0,1]).mean()
    means.to_csv(p/'motion.csv')
    print(means.groupby(level=1).mean().to_string())
run()
