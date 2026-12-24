import p8_j as p
from p8_j import X,t,load,Decoder,GRU512,P,pd,np
p.seed=0
rows=[]
def edit(s,base,ks,target):
    q,h=s
    d=((base-q)[:,ks]+target)@p.C[ks]
    z=(h+d/d.norm(dim=1,keepdim=True).clamp_min(1)).clamp(-1,1)
    return q+(z-h)@p.W,z

def save(job,arm,j,s,base,initial):
    y=(s[0]-base[0]).rad2deg()
    h=s[1]-base[1]
    r=y.view(200,5,4).square().mean(2).sqrt()
    other=y[:,[0,1,2,3,*range(8,20)]].abs().mean(1)
    rest=y[:,[0,1,2,3,*range(12,20)]].abs().mean(1)
    vals=dict(index=y[:,5],middle=y[:,9],other=other,rest=rest,
              **{f'r{i}':r[:,i] for i in range(5)})
    if job=='L':
        vals['R']=y[:,9]/initial
        vals['residual']=y[:,5].abs()
    else:
        vals['global_norm']=h[:,:256].norm(dim=1)
        vals['other_local']=t.cat([h[:,256:362],h[:,468:]],1).norm(dim=1)
    rows.append(pd.DataFrame(dict(job=job,model=p.name,arm=arm,ms=j*10,id=range(200),
        **{k:v.cpu().numpy() for k,v in vals.items()})))

def modes():
    for arm in 'ABCDE':
        s=p.init
        for j in range(50):
            s=p.step(s,X[:,60+j])
            s=edit(s,p.ref[j][0],[9] if arm=='E' else [5,9],np.pi/12*min(1,(j+1)/10))
        for _ in range(10):
            s=edit(s,p.ref[49][0],[9] if arm=='E' else [5,9],np.pi/12)
        initial=(s[0]-p.ref[49][0])[:,9].rad2deg()
        assert (initial-15).abs().max()<.01
        save('L',arm,0,s,p.ref[49],initial)
        for j in range(1,201):
            s=p.step(s,X[:,109+j])
            base=p.ref[49+j]
            if arm in 'AB' and j<=10:
                s=edit(s,base[0],[4,5,6,7],0)
            if arm in 'AC':
                s=edit(s,base[0],[9 if arm=='A' else 5],np.pi/12)
            if j in p.times:
                save('L',arm,j,s,base,initial)

def paths():
    q,h=p.ref[0]
    a,b=edit((q,h),q,[5],np.pi/12)
    for _ in range(15):
        a,b=edit((a,b),q,[5],np.pi/12)
    assert ((a-q)[:,5].rad2deg()-15).abs().max()<.01
    assert (b-h)[:,:362].abs().max()<1e-6 and (b-h)[:,468:].abs().max()<1e-6
    grad=load('P8/GLMD.pt')[1][1,:256].cuda()
    d=t.nn.functional.normalize(grad,dim=0)
    global_edit=h.clone()
    global_edit[:,:256]=(h[:,:256]+d*(b-h).norm(dim=1,keepdim=True)).clamp(-1,1)
    for arm in ['open','hidden_only','pose_only','global_only','block_feedback','block_global','block_other','sham']:
        s={'hidden_only':(q,b),'pose_only':(a,h),'global_only':(q,global_edit),'sham':(q,h)}.get(arm,(a,b))
        save('K',arm,0,s,p.ref[0],None)
        for j in range(1,201):
            x=X[:,60+j]
            base=p.ref[j]
            y,z=s
            if arm in ['block_feedback','block_global','block_other']:
                u=y.clone()
                if arm=='block_feedback':
                    u[:,4:8]=p.ref[j-1][0][:,4:8]
                g=p.m.global_cell(t.cat([x,u],1),z[:,:256])
                source=base[1][:,:256] if arm=='block_global' else g
                p.m.mode='global_fixed'
                s=p.step((y,t.cat([source,z[:,256:]],1)),x)
                if arm=='block_other':
                    alt=p.step((y,t.cat([base[1][:,:256],z[:,256:]],1)),x)
                    alt[0][:,4:8]=s[0][:,4:8]
                    alt[1][:,362:468]=s[1][:,362:468]
                    s=alt
                s[1][:,:256]=g
                p.m.mode='normal'
            else:
                s=p.step(s,x)
            if j in [1,2,5,*p.times]:
                save('K',arm,j,s,base,None)

for p.name in ['B1','GLMD']:
    p.b1=p.name=='B1'
    p.m=(GRU512() if p.b1 else Decoder()).cuda().eval()
    p.m.load_state_dict(load('glmd/B1/best.pt' if p.b1 else 'glmd/evaluation/locked.pt')['model'])
    p.setup()
    modes()
    if not p.b1:
        paths()
df=pd.concat(rows)
assert df.query("arm=='sham'").other.max()==0
print(df.query("ms==1000").groupby(['model','arm'])[['index','R','other']].mean())
df.to_csv(P/'KL.csv',index=False)
