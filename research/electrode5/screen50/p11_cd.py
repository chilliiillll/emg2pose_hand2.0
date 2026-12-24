from p8_m import t,load,Path,GRU512
from gleval import Decoder
from p6b_control import smooth,output
import pandas as pd
import numpy as np
t.set_grad_enabled(False)
t.set_num_threads(10)
P=Path('P11')
ids=t.arange(200,device='cuda').repeat_interleave(8)
amp=t.tensor([-30.,-20,-10,-5,5,10,20,30],device='cuda').repeat(200)
users=pd.read_csv('P7/test.csv').user.values
def score(Y,model,mode,active,cost):
    r=Y[:,:,5].abs()
    e=(Y[:,:,9]-amp[:,None]).abs()
    dual=((Y[:,9,5]-amp).abs()<=.5)&(e[:,9]<=.5)
    other=Y[:,:,[0,1,2,3,*range(12,20)]]
    vals=t.stack([dual,dual&(r[:,59]<=1)&(e[:,59]<=.5),r[:,39],r[:,59],r[:,139],
        Y[:,59,9]/amp,Y[:,109,9]/amp,Y[:,139,9]/amp,
        other[:,:60].square().mean((1,2)).sqrt(),other.square().mean((1,2)).sqrt(),cost],1)
    df=pd.DataFrame(vals.cpu().numpy(),columns='dual success r400 r600 r1400 m600 m1100 m1400 spill600 spill cost'.split())
    return df.assign(model=model,mode=mode,active=active,user=np.repeat(users,8),id=ids.cpu().numpy(),amp=amp.cpu().numpy())

import os,time
seed=os.getenv('FINAL_SEED','42')
dest=P/'final'/seed if 'FINAL_SEED' in os.environ else P
dest.mkdir(parents=True,exist_ok=True)
def evaluate(model,mode,active,project=False,reset=False,timing=None):
    local=model=='FT1'
    path=P/'H'/seed/model
    m=(Decoder() if local else GRU512()).cuda().eval()
    m.load_state_dict(load(path/'decoder.pt'))
    C=load(path/'C.pt').cuda()
    u,q=load(path/'test.pt')
    u,q=u.cuda(),q.cuda()
    if project:
        w=m.head.weight
        basis=t.linalg.qr(t.cat([w[:4],w[12:]]).T.double()).Q.float()
    def tick(s,x,fb):
        if not local:
            h=m.cell(t.cat([x,fb],1),s[1])
            return m.head(h),h
        g=m.global_cell(t.cat([x,fb],1),s[1][:,:256])
        m.mode='global_fixed'
        return m.tick(x,s[0],t.cat([g,s[1][:,256:]],1))
    if timing is not None:
        q,u=q[:1],u[:1]
    idx=ids if timing is None else ids[:1]
    target=amp if timing is None else amp[:1]
    s=q,q.new_zeros(len(q),C.size(1))
    for v in u[:,:60].unbind(1):
        s=tick(s,v,s[0])
    s=n=tuple(v[idx] for v in s)
    Y=[]
    cost=amp*0
    for j in range(140):
        x=u[idx,60+j]
        if timing is not None:
            t.cuda.synchronize()
            start=time.perf_counter_ns()
            if mode=='single':
                s=tick(s,x,s[0])
                t.cuda.synchronize()
                timing.append((j+1,(time.perf_counter_ns()-start)/1e6))
                continue
        fb=s[0].clone()
        if mode=='isolate' or (mode=='balance' and j<40):
            fb[:,4:12]=n[0][:,4:12]
        n=tick(n,x,n[0])
        q,h=tick(s,x,fb)
        v=target.deg2rad()*smooth((j+1)/10)
        e=t.zeros_like(q)
        if j<40:
            e[:,4:8]=(n[0]-q)[:,4:8]
            e[:,5]+=v*(1 if j<10 else 1-smooth((j-9)/30))
        if j<10 or active:
            e[:,8:12]=(n[0]-q)[:,8:12]
            e[:,9]+=v
        z=e@C
        nh=(h+z/(z.norm(dim=1,keepdim=True)/3).clamp_min(1)).clamp(-1,1)
        if timing is None:cost=cost+(nh-h).norm(dim=1)
        if reset and j==39:
            assert local
            if timing is None:cost=cost+(nh[:,362:468]-n[1][:,362:468]).norm(dim=1)
            nh[:,362:468]=n[1][:,362:468]
        if project:
            corr=((nh-n[1])@basis)@basis.T
            if timing is None:cost=cost+corr.norm(dim=1)
            nh=nh-corr
        s=output(m,nh),nh
        if timing is not None:
            t.cuda.synchronize()
            timing.append((j+1,(time.perf_counter_ns()-start)/1e6))
            continue
        Y.append((s[0]-n[0]).rad2deg())
    if timing is not None:return
    return score(t.stack(Y,1),model,mode,active,cost)

if __name__=='__main__':
    rows=[]
    for model in ['FT1','B1']:
        for mode in ['open','balance','isolate']:
            for active in [True,False]:
                df=evaluate(model,mode,active)
                print(model,mode,active,df[['dual','success','m1100','spill600']].mean().round(5).tolist())
                rows.append(df)
    pd.concat(rows).to_csv(dest/'CD.csv',index=False)
