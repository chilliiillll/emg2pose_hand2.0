import os,sys
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
sys.path[:0]=['../e2e896','..','P6/upstream']
from p6b_control import *
t.set_num_threads(10)
t.set_grad_enabled(False)
run_dir=Path('P6B/run.LGeDBpTX')
P=Path('P11')
def trial(name,old):
    model,stats=network(name,run_dir)
    local=name!='B1'
    m=model.decoder
    if local:
        m=Decoder().cuda().eval()
        m.load_state_dict(model.decoder.state_dict())
    if old:
        x,users=samples(model,stats,'test')
        net=Policy(local).cuda().eval()
    else:
        path=Path('Plus')/(name+'_42')
        if len(sys.argv)>2:
            path=Path('P11/H')/sys.argv[2]/name
            m.load_state_dict(load(path/'decoder.pt'))
            u,q=load(path/'test.pt')
        else:
            u,q,*_=load(path/'long.pt' if name.startswith('FT') else Path('P8/test.pt'))
        x=t.cat([u[:,:120],q[:,None].expand(-1,120,-1)],2).cuda()
        users=pd.read_csv('P8/test.csv').user.values
        C=(load(path/'C.pt') if name.startswith('FT') or len(sys.argv)>2 else load(f'P8/{name}.pt')[0]).cuda()
    initial=warm(m,x)
    ids=t.arange(len(x),device='cuda').repeat_interleave(8)
    amp=x.new_tensor([-30,-20,-10,-5,5,10,20,30]).repeat(len(x))
    rows=[]
    for a,k in enumerate(JOINTS):
        for b,l in enumerate(JOINTS):
            if a==b:continue
            for mode in (['legacy'] if old else ['open','balance','isolate','free','guard']):
                if sys.argv[1]=='reset':
                    if mode not in ('open','balance','isolate'):continue
                    mode={'open':'reset_open','balance':'reset_free','isolate':'reset'}[mode]
                s=n=tuple(z[ids] for z in initial)
                last=s[0]
                d=[]
                cap=clip=cost=amp*0
                for j in range(60):
                    u=x[ids,60+j,:40]
                    prev=s[0]
                    fb=prev
                    if mode in ['balance','isolate','guard','reset','reset_free','reset_open'] and (j<40 or mode not in ['balance','reset_open']):
                        fb=prev.clone()
                        for i in (a,b):
                            fb[:,4*i:4*i+4]=n[0][:,4*i:4*i+4]
                    n=step(m,n,u)
                    q,h=step(m,(fb,s[1]),u)
                    if local and fb is not prev:
                        m.mode='global_fixed'
                        q,h=m.tick(u,prev,t.cat([h[:,:256],s[1][:,256:]],1))
                        m.mode='normal'
                    v=amp.deg2rad()*smooth((j+1)/10)
                    cmd=[] if mode in ['free','reset_free'] and j>=10 else [(b,l,v)]
                    if j<40 or mode=='guard':
                        cmd.append((a,k,v*(1 if j<10 else 1-smooth((j-9)/30))))
                    if old:
                        z=sum(net(prev,last,s[1],ids*0+i,g,(n[0]-q)[:,r]+g) for i,r,g in cmd)
                    else:
                        e=t.zeros_like(q)
                        for i,r,g in cmd:
                            e[:,4*i:4*i+4]=(n[0]-q)[:,4*i:4*i+4]
                            e[:,r]+=g
                        z=e@C
                    norm=z.norm(dim=1,keepdim=True)
                    cap=cap+(norm[:,0]>3).float()
                    z=z/(norm/3).clamp_min(1)
                    if old:z=z*(F.pad(net.scale.flatten(),(256,0)) if local else net.scale[0])
                    nh=(h+z).clamp(-1,1)
                    if mode.startswith('reset') and j==39:
                        sl=slice(256+a*106,362+a*106)
                        cost=cost+(nh-h).norm(dim=1)
                        h=nh.clone()
                        nh[:,sl]=n[1][:,sl]
                    clip=clip+((h+z)!=nh).any(1).float()
                    cost=cost+(nh-h).norm(dim=1)
                    s=output(m,nh),nh
                    last=prev
                    d.append((s[0]-n[0]).rad2deg())
                y=t.stack(d,1)
                dual=((y[:,9,k]-amp).abs()<=.5)&((y[:,9,l]-amp).abs()<=.5)
                r=y[:,:,k].abs()
                err=(y[:,:,l]-amp[:,None]).abs()
                ok=dual&(r[:,-1]<=1)&(err[:,-1]<=.5)
                other=y[:,:,[i for i in range(20) if i//4 not in (a,b)]]
                vals=t.stack([dual,ok,r[:,39],r[:,49],r[:,59],err[:,-1],y[:,-1,l]/amp,other.square().mean((1,2)).sqrt(),cap,clip,cost,err[:,10:].amax(1)],1)
                frame=pd.DataFrame(vals.cpu().numpy(),columns='dual success r400 r500 r600 hold_error retained spill cap clip cost peak_error'.split())
                rows.append(frame.assign(mode=mode,model=name,user=np.repeat(users,8),finger=a,other=b,amp=amp.cpu().numpy(),id=ids.cpu().numpy()))
    df=pd.concat(rows,ignore_index=True)
    dest=path if len(sys.argv)>2 else P
    df.to_csv(dest/(name+'_'+sys.argv[1]+'.csv'),index=False)
    print(name,df.groupby('mode')[['dual','success','r400','r600','retained','spill','cost']].mean(),flush=True)
    if old and name in ['GLMD','B1']:
        orig=pd.read_csv(P/'legacy.csv').query('model==@name')
        print('mismatch',sum(orig.success.values!=df.success.values))
        fail=df[df.success==0]
        print('fail',len(fail),'rebound',sum((fail.r400<=1)&(fail.r600>1)),'capped',sum(fail.cap>0),'clipped',sum(fail['clip']>0))
for name in ['GLMD','B1','FT1','FT2']:
    if len(sys.argv)>2 and name not in ['FT1','B1']:continue
    if name=='B1' and sys.argv[1]=='reset':continue
    trial(name,sys.argv[1]=='old')
