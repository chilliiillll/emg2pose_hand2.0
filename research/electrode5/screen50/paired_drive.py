import numpy as np,torch as t,csv
from pathlib import Path
t.set_num_threads(1)
out=Path('D123')
def read(p):return t.load(p,weights_only=True)
def write(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
weights=np.random.default_rng(42).multinomial(5000//50,[.01]*100,5000)
def ci(x,mask):
    a=(x*mask).reshape(100,-1).sum(1)
    b=mask.reshape(100,-1).sum(1)
    if not b.sum():return [np.nan]*3
    den=weights@b
    return [a.sum()/b.sum(),*np.percentile((weights@a)[den>0]/den[den>0],[2.5,97.5])]
ns=[10,20,50,100]
targets=np.array([-1,-5,-10,-20,-30,1,5,10,20,30])
shape=(100,4,10)
Y=np.broadcast_to(targets,shape)
T=np.broadcast_to(np.array(ns)[None,:,None]*10,shape)
groups=[(0,0,T>0)]+[(n,y,((T==n) if n else T>0)&((Y==y) if y else T>0)) for n in [0,100,200,500,1000] for y in [0,*targets] if n or y]
main={}
match={}
summary=[]
for m in ['896','C1','C3','C0']:
    for steps in [500,1000]:
        values=np.zeros((*shape,5))
        for j,n in enumerate(ns):
            for rank in range(2):
                suffix=f'{m}-{rank}-{n}.pt'
                b=read(Path(f'drive_{steps}')/suffix)
                if steps==1000:
                    assert t.equal(b['records'][:11],read(Path('drive_500')/suffix)['records'])
                assert np.array_equal(b['target'].numpy(),np.tile(np.repeat(targets,4),50))
                assert np.array_equal(b['state'].numpy(),np.repeat(np.arange(rank,100,2),40))
                idx=b['loss'].view(-1,4).argmin(1)+t.arange(500)*4
                _,err,spill=b['records'][-1,:,idx]
                residual=b['delta'][idx,-1,5].abs()
                values[rank::2,j]=t.stack([err,spill,(err<=.5).float(),residual,b['delta'][idx,n,5]],1).view(50,10,5).numpy()
                if m in ['C1','C3'] and steps==500:
                    a=read(out/f'match-{m}-{rank}-{n}.pt').numpy().reshape(500,4,5)
                    ok=abs(a[:,:,0]-b['target'].numpy().reshape(500,4))<=.05
                    sel=np.where(ok,a[:,:,1],np.inf).argmin(1)
                    match.setdefault(m,np.zeros((*shape,5)))[rank::2,j]=a[np.arange(500),sel].reshape(50,10,5)
        main[m,steps]=values
        for ms,y,mask in groups:
            err,spill,hit,res,angle=values[mask].mean(0)
            row=dict(model=m,steps=steps,ms=ms,target=y,mae=err,spill=spill,hit=hit,residual500=res,angle=angle)
            summary.append(row)
            if not ms and not y:print(m,steps,err,spill,hit,res)
write('D1',summary)
diffs=[]
for a,b in [((m,1000),(m,500)) for m in ['896','C1','C3','C0']]+[(('C1',500),(m,500)) for m in ['896','C0','C3']]:
    for j,key in enumerate(['error','spill','hit','residual']):
        val,l,h=ci((main[a]-main[b])[...,j],T>0)
        diffs.append(dict(first=str(a),second=str(b),metric=key,diff=val,low=l,high=h))
write('D1paired',diffs)
rows=[]
a,b=match['C1'],match['C3']
ha,hb=abs(a[...,0]-Y)<=.05,abs(b[...,0]-Y)<=.05
for ms,y,mask in groups:
    both=mask&ha&hb
    row=dict(ms=ms,target=y,total=mask.sum(),C1hit=ha[mask].mean(),C3hit=hb[mask].mean(),paired=both.sum())
    for m,x in match.items():
        z=x[both]
        for j,k in enumerate(['angle','spill','other_fingers','edit','scale']):
            row[m+k]=z[:,j].mean() if len(z) else np.nan
        row[m+'ratio']=(abs(z[:,0])/z[:,1]).mean() if len(z) else np.nan
    for j,k in [(1,'spill'),(2,'fingers'),(3,'edit')]:
        row[k],row[k+'Lo'],row[k+'Hi']=ci(b[...,j]-a[...,j],both)
    row['hit'],row['hitLo'],row['hitHi']=ci(hb.astype(float)-ha,mask)
    rows.append(row)
write('D3',rows)
print(rows[0])
