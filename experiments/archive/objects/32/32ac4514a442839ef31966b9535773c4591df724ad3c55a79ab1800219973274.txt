import torch as t
import pandas as pd
import glmd_v2 as v
from phase_c import inverse
import control46 as c

for key in ('initial','refs','tick','u','device','m','load','out'):
    setattr(v,key,getattr(c,key))
scale=c.load(c.out/'scale.pt').cuda()
dest=c.out/'eval20'
dest.mkdir(exist_ok=True)
seen={x['user'] for x in c.meta[:100]}
amps=t.tensor([-30,-20,-10,-5,5,10,20,30],device='cuda').deg2rad()
ids=t.arange(100,200,device='cuda').repeat_interleave(8)
target=amps.repeat(100)
rows=[]
def analytic(state,velocity,f,goal,error):
    return None,inverse(c.m,scale[316:].view(5,106),f,error),error*0

def record(data,label,f,n):
    df=pd.DataFrame(data.cpu().numpy(),columns=['hit','hold','spill','release','jump','stable'])
    df['id']=ids.cpu().tolist()
    df['amp']=target.rad2deg().round().cpu().tolist()
    df['finger']=f
    df['model']=label
    df['frames']=n
    df['subset']=[c.meta[i]['user'] not in seen for i in df.id]
    rows.append(df)

@t.no_grad()
def evaluate(label,net):
    for f,k in enumerate(v.JOINTS):
        _,short=v.rollout(net,f,ids,target)
        record(t.cat([short,t.full_like(short[:,:1],float('nan'))],1),label,f,10)
        s=tuple(x[ids] for x in c.initial)
        last=s[0]
        path=[]
        for j in range(510):
            u=drives[:,j].repeat_interleave(8,0)
            goal=target*v.progress('D',min(1,(j+1)/10))
            e=natural[:,j,k].repeat_interleave(8)+goal-c.tick(s,u)[0][:,k]
            dg,dl,_=net(s,s[0]-last,f,goal,e)
            last=s[0]
            s=c.tick(s,u,dh=dg,dl=dl)
            path.append((s[0]-natural[:,j].repeat_interleave(8,0)).rad2deg())
        d=t.stack(path,1)
        err=(d[:,:,k]-target.rad2deg()[:,None]).abs()
        spill=t.cat([d[:,:,:k],d[:,:,k+1:]],2)
        for n in [50,100,200,500]:
            hold=err[:,10:10+n]
            nan=t.full_like(err[:,0],float('nan'))
            record(t.stack([(err[:,9]<=.5).float(),hold.mean(1),
                spill[:,10:10+n].square().mean((1,2)).sqrt(),nan,nan,
                (hold.amax(1)<=.5).float()],1),label,f,n)
    print(label,'done',flush=True)

seq=[x[0][60:570] for x in c.pairs[100:]]
lengths=[len(x) for x in seq]
drives=t.nn.utils.rnn.pad_sequence(seq,batch_first=True).cuda()
assert drives.shape[1]==510
s=tuple(x[100:] for x in c.initial)
ys=[]
for u in drives.unbind(1):
    s=c.tick(s,u)
    ys.append(s[0])
natural=t.stack(ys,1)
evaluate('G9',analytic)
for rank in [1,4]:
    ck=c.load(c.out/f'Local{rank}'/'last.pt')
    assert (ck['epoch'],ck['rank'],ck['backbone'])==(20,rank,46)
    net=v.Controller(c.m,scale,rank,False).cuda()
    net.load_state_dict(ck['net'])
    evaluate(f'L{rank}',net.eval())
df=pd.concat(rows,ignore_index=True)
df=df[df.id.map(dict(enumerate(lengths,100)))>=df.frames+10]
assert df[['hit','hold','spill']].notna().all().all()
df.to_csv(dest/'cases.csv',index=False)
for name,x in [('all',df),('subset',df[df.subset])]:
    g=x.groupby(['frames','model'])
    result=g[['hit','hold','spill','release','jump','stable']].mean()
    result['n']=g.size()
    print(name,result.round(5).to_string())
    result.to_csv(dest/f'{name}.csv')
