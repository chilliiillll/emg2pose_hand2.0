import numpy as np,torch as t,csv
from pathlib import Path
t.set_num_threads(1)
out=Path('D456')
def read(p):return t.load(p,weights_only=True)
def write(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
W=np.random.default_rng(42).multinomial(100,[.01]*100,5000).astype(float)
ns=[10,20,50,100]
targets=np.array([-1,-5,-10,-20,-30,1,5,10,20,30])
shape=(100,4,10)
Y=np.broadcast_to(targets,shape)
T=np.broadcast_to(np.array(ns)[None,:,None]*10,shape)
groups=[(n,y,((T==n) if n else T>0)&((Y==y) if y else T>0)) for n in [0,100,200,500,1000] for y in [0,*targets]]
def values(m,j,steps):
    path=Path(f'drive_{steps}') if j==5 else out/str(j)
    v=np.zeros((*shape,11))
    for k,n in enumerate(ns):
        for r in range(2):
            b=read(path/f'{m}-{r}-{n}.pt')
            assert np.array_equal(b['state'],np.repeat(np.arange(r,100,2),40))
            assert np.array_equal(b['target'],np.tile(np.repeat(targets,4),50))
            idx=b['loss'].view(-1,4).argmin(1)+t.arange(500)*4
            _,err,spill=b['records'][-1,:,idx]
            d=b['delta'][idx]
            ref=read(Path('formal_reach')/f'{m}-{r}-base.pt')['ref'][:,n,j]
            goal=ref.repeat_interleave(10)+b['target'][idx]
            ok=(goal>=(-90 if j==2 else -45))&(goal<=(100 if j==2 else 110))
            fingers=d[:,1:n+1].reshape(500,n,5,4).square().mean((1,3)).sqrt()
            v[r::2,k]=t.cat([t.stack([err,spill,(err<=.5).float(),d[:,-1,j].abs(),d[:,n,j],ok.float()],1),fingers],1).reshape(50,10,11)
    return v
def paired(a,b,key,steps,rows,extra=True):
    for ms,y,mask in groups:
        ok=mask&extra
        if not ok.any():continue
        den=W@ok.reshape(100,-1).sum(1).astype(float)
        num=W@((a-b)*ok).reshape(100,-1).sum(1)
        l,h=np.percentile(num[den>0]/den[den>0],[2.5,97.5])
        row=dict(steps=steps,ms=ms,target=y,metric=key,count=ok.sum(),C1=a[ok].mean(),C0=b[ok].mean(),diff=(a-b)[ok].mean(),lo=l,hi=h)
        rows.append(row)
        if not ms and not y:print(key,steps,*[round(float(i),6) for i in list(row.values())[4:]])
rows=[]
for steps in [500,1000]:
    a,b=[values(m,5,steps) for m in ('C1','C0')]
    for k,label in enumerate(['mae','spill','hit','residual']):
        paired(a[...,k],b[...,k],label,steps,rows)
def matched(m):
    a=np.zeros(shape)
    for r in range(2):
        for k,n in enumerate(ns):
            z=read(Path('D123')/f'match-{m}-{r}-{n}.pt').numpy().reshape(50,10,4,5)
            a[r::2,k]=np.where(abs(z[...,0]-targets[None,:,None])<=.05,z[...,1],np.inf).min(2)
    return a
a,b=matched('C1'),matched('C0')
ok=np.isfinite(a)&np.isfinite(b)
paired(np.where(ok,a,0),np.where(ok,b,0),'matched',500,rows,ok)
write('D4',rows)
rows=[]
for m in ['C1','896','C3','C0']:
    for joint in [2,5,9,13,17]:
        v=values(m,joint,500)
        for ms,y,mask in groups:
            for filt in [0,1]:
                keep=mask&(v[...,5]>0) if filt else mask
                if not keep.any():continue
                z=v[keep]
                other=np.delete(z[:,6:],joint//4,axis=1)
                row=dict(model=m,joint=joint,ms=ms,target=y,filtered=filt,count=len(z),mae=z[:,0].mean(),spill=z[:,1].mean(),hit=z[:,2].mean(),residual=z[:,3].mean(),response=(z[:,4]*np.sign(Y[keep])).mean(),other_rms=np.sqrt((other**2).mean(1)).mean())
                for k in range(5):row['finger'+str(k)]=z[:,6+k].mean()
                rows.append(row)
                if not ms and not y and filt:print(m,joint,len(z),*[round(row[key],4) for key in ['mae','hit','other_rms']])
    write('D6',rows)
