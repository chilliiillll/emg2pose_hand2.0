from audit_drive import *
import json,numpy as np,csv
from pathlib import Path
out=Path('D123')
out.mkdir(exist_ok=True)
t.set_num_threads(2)
states=load(root/'states.pt')
q=t.stack([s[4] for s in states]).cuda()
x=t.stack([s[3] for s in states]).cuda()
def write(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
rows=[]
swaps=[]
channels=[]
for name in ('896','C1','C3','C0'):
    if name=='896':
        m,stats=model896()
    else:
        m=net()
        stats=json.loads(Path('../gru/normalization.json').read_text())
        if name!='C0':m.decoder.load_state_dict(load(name+'-best.pt'))
    dec=m.cuda().eval().requires_grad_(False).decoder
    z=(x-t.tensor(stats['mean'],device='cuda').float())/t.tensor(stats['std'],device='cuda').float()
    u=t.cat([m._encode_windows(v) for v in z[:,-4200-m.history_samples:].transpose(1,2).contiguous().split(5)])
    warm=dec(u[:,:61],q)
    u=u[:,60:]
    def pred(a):
        k=len(a)//100
        return dec(a,warm['angles'][:,-1].repeat_interleave(k,0),hidden=warm['final_hidden'].repeat_interleave(k,0))['angles'][:,-1].rad2deg()
    arch='eval/'+(name if name in ('896','C0') else name+'-best')
    data=json.loads(Path(arch+'/swap.json').read_text())['rows']
    for task,cond in sorted(set((r['task'],r['condition']) for r in data)):
        g={}
        for r in data:
            if (r['task'],r['condition'])==(task,cond):
                g.setdefault(r['file'],[]).append([r['target_deg'],r['hit'],r['other_deg']])
        a,b,c=np.mean([np.mean(v,0) for v in g.values()],0)
        swaps.append(dict(model=name,task=task,condition=cond,files=len(g),target=a,hit=b,other=c))
    for n in (10,20,50,100):
        v=u[:,:n+1]
        d=t.zeros_like(v[:,0],requires_grad=True)
        y=pred(v+d[:,None])
        grad=t.autograd.grad(y[:,5].sum(),d)[0]
        norm=t.nn.functional.normalize
        loc=norm(grad)
        glob=norm(grad.sum(0)-grad)
        ref=y.detach()
        row=dict(model=name,ms=n*10,mean=float(v.mean()),std=float(v.std()),sat=float(((v<.01)|(v>.99)).float().mean()),low=float((v<.05).float().mean()),high=float((v>.95).float().mean()),gain=float(grad.norm(dim=1).mean()),cos=float(((loc.sum(0)**2).sum()-100)/9900))
        for label,vec in [('local',loc),('global',glob)]:
            for sign in [-1,1]:
                delta=pred((v+sign*.05*vec[:,None]).clamp(0,1))-ref
                row[label+str(sign)]=float(sign*delta[:,5].mean())
                row[label+str(sign)+'spill']=float(delta[:,[j for j in range(20) if j!=5]].square().mean(1).sqrt().mean())
        ab=v[:,None]*(1-t.eye(40,device='cuda')[None,:,None])
        effects=(pred(ab.flatten(0,1)).view(100,40,20)-ref[:,None]).abs().mean(0)
        a=effects[:,5]
        row['top5_share']=float(a.topk(5).values.sum()/a.sum())
        for j in range(40):
            channels.append(dict(model=name,ms=n*10,channel=j,index_deg=float(a[j]),all_deg=float(effects[j].mean())))
        if n!=100:
            s=np.load('four/full/J_'+arch.split('/')[-1]+'_'+str(n*10)+'.npz')['singular'].mean(0)
            for j in range(20):row['sv'+str(j+1)]=s[j]
        rows.append(row)
    print(name,rows[-2],flush=True)
write('diagnosis',rows)
write('swap',swaps)
write('ablation',channels)
