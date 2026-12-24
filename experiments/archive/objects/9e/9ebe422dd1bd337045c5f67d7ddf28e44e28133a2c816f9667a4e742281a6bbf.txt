import p10 as p
from p10 import t,np,pd,load,Path
from gltrain import GRU512
from time import perf_counter
t.set_grad_enabled(False)
root=Path('P6B/run.LGeDBpTX')
P=Path('P11')
rows=[]
for key in ['drift','mae_50','mae_300','mae_500','mae_1000','mae_2000']:
    d=pd.read_csv(root/'evaluation'/(key+'.csv'))
    rows.append(d.assign(metric=key))
print(pd.concat(rows).tail(4))
pd.concat(rows).to_csv(P/'long.csv',index=False)
b=GRU512().cuda().eval()
b.load_state_dict(load('glmd/B1/best.pt')['model'])
p.m.load_state_dict({k[8:]:v for k,v in load(root/'FT1/best.pt')['model'].items() if k.startswith('decoder.')})
W=b.head.weight
basis=t.linalg.qr(t.cat([W[:4],W[8:]]).T.double()).Q.float()
x,q,*_=load('Plus/FT1_42/long.pt')
x,q=x[:1].cuda(),q[:1].cuda()
def step(s,v,local):
    if local:return p.m.tick(v,*s)
    h=b.cell(t.cat([v,s[0]],1),s[1])
    return b.head(h),h
rows=[]
for name in ['B1','FT1','projection','projection','FT1','B1']:
    local=name=='FT1'
    C=load('Plus/FT1_42/C.pt').cuda() if local else load('P8/B1.pt')[0].cuda()
    nat=q,q.new_zeros(1,C.shape[1])
    for v in x[:,:60].unbind(1):
        nat=step(nat,v,local)
    s=nat
    for i,v in enumerate(x[:,60:510].unbind(1)):
        t.cuda.synchronize()
        start=perf_counter()
        if local:
            fb=s[0].clone()
            fb[:,4:8]=nat[0][:,4:8]
            s=p.tick(s,v,fb)
        else:
            fb=s[0].clone()
            fb[:,4:8]=nat[0][:,4:8]
            s=step((fb,s[1]),v,False)
        nat=step(nat,v,local)
        e=nat[0][:,4:8]-s[0][:,4:8]
        e[:,1]+=np.pi/12
        h=(s[1]+e@C[4:8]).clamp(-1,1)
        if name=='projection':
            h=h-((h-nat[1])@basis)@basis.T
        if local:
            y=t.baddbmm(p.m.out_b,h[:,256:].reshape(5,1,106),p.m.out_w).reshape(1,20)
        else:y=b.head(h)
        s=y,h
        t.cuda.synchronize()
        if i>=50:rows.append((name,(perf_counter()-start)*1000))
d=pd.DataFrame(rows,columns=['model','ms'])
print(d.groupby('model').ms.quantile([.5,.95]))
d.to_csv(P/'latency.csv',index=False)
