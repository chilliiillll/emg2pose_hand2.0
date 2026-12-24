from base import *
import sys,copy
torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32=True
B=340
def data(split,n):
    u=torch.empty(n,500,40,device='cuda')
    y=torch.empty(n,500,20,device='cuda')
    pos=0
    for f in sorted(Path(split).glob('[0-9]*.pt')):
        assert int(f.stem)==pos
        x,z=load(f)
        u[pos:pos+len(x)].copy_(x)
        y[pos:pos+len(z)].copy_(z)
        pos+=len(x)
    assert pos==n
    return u,y

def natural(pred,y,mae=0,disp=0):
    e=pred-y
    loss=.6*e[:,1:].square().mean()+.2*(100*e.diff(dim=1)).square().mean()
    if mae: loss=loss+mae*e[:,1:].abs().mean()
    if disp: loss=loss+disp*(e[:,20:]-e[:,:-20]).abs().mean()
    return loss

def control(m,u,y,p):
    a,b,j,s=p.T
    x=u[a,:81]
    state=m(x[:,:61],y[a,0])
    alpha=torch.linspace(0,1,5,device=u.device)[None,:,None,None]
    mixed=torch.lerp(x[:,None,60:],u[b,None,60:81],alpha)
    q=state['angles'][:,-1].repeat_interleave(5,0)
    h=state['final_hidden'].repeat_interleave(5,0)
    z=m(mixed.flatten(0,1),q,hidden=h)['angles'][:,10::10].reshape(-1,5,2,20)
    delta=(z-z[:,:1]).rad2deg()
    target=delta.gather(3,j[:,None,None,None].expand(-1,5,2,1)).squeeze(-1)*s[:,None,None]
    mono=(.05-target.diff(dim=1)).relu().mean()
    direction=(alpha[0,1:,0,0,None]*1.5-target[:,1:]).relu().mean()
    other=(torch.arange(20,device=u.device)[None,:]//4!=j[:,None]//4)
    select=(delta[:,1:].abs()*other[:,None,None]).sum(-1).mean()/16
    return mono,direction,select

def backward(k,m,u,y,x,t,p):
    nat=natural(m(x,t[:,0])['angles'],t)
    loss=nat
    terms=[]
    if k!='C1':
        terms=control(m,u,y,p)
        loss=loss+.05*terms[0]
        if k=='C3': loss=loss+.01*terms[1]+.005*terms[2]
    loss.backward()
    return [nat.detach(),*[v.detach() for v in terms]]

def capture(k,m,u,y,x,t,p):
    inputs=[v.clone() for v in (x,t,p)]
    def compute():
        m.zero_grad(set_to_none=True)
        return backward(k,m,u,y,*inputs)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compute()
        expected=compute()
        reference=[v.grad.clone() for v in m.parameters()]
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        outputs=compute()
    grads=[v.grad for v in m.parameters()]
    def replay(x,t,p):
        for buf,val in zip(inputs,(x,t,p)):buf.copy_(val)
        for param,g in zip(m.parameters(),grads):param.grad=g
        graph.replay()
        return outputs
    for _ in range(2):
        replay(x,t,p)
        torch.testing.assert_close(outputs,expected,rtol=0,atol=0)
        torch.testing.assert_close(grads,reference,rtol=0,atol=0)
    print(k,'graph loss and gradient match',time.ctime())
    return replay

def main():
    rank=int(sys.argv[1])
    arms=['C2','C1'] if rank==2 else ['C3']
    m0=net().decoder.cuda()
    pairs=load('pairs.pt').cuda()
    u,y=data('train',92417)
    vu,vy=data('val',9510)
    print('cache loaded',len(u),len(vu),time.ctime())
    models={}
    for arm in arms:
        m=copy.deepcopy(m0)
        opt=torch.optim.AdamW(m.parameters(),lr=.00003,weight_decay=.0001,fused=True)
        models[arm]=(m,opt)
    last=Path(f'gpu{rank}.pt')
    step=0
    best={k:float('inf') for k in arms}
    if last.exists():
        ck=load(last)
        step,best=ck['step'],ck['best']
        for k,(m,opt) in models.items():
            m.load_state_dict(ck[k][0])
            opt.load_state_dict(ck[k][1])
    start_step=step
    graphs={}
    print('resume',step,time.ctime())
    def checkpoint():
        save(dict(step=step,best=best,**{k:(m.state_dict(),opt.state_dict()) for k,(m,opt) in models.items()}),last)
    n=(len(u)+B-1)//B
    for epoch in range(step//n,int(os.environ.get('EPOCHS','50'))):
        order=torch.randperm(len(u),generator=torch.Generator().manual_seed(42+epoch)).cuda()
        for i,idx in enumerate(order.split(B)):
            if epoch*n+i<start_step: continue
            x,t=u[idx],y[idx]
            p=pairs[torch.randint(len(pairs),(128,),generator=torch.Generator().manual_seed(100000+step)).cuda()]
            for k,(m,opt) in models.items():
                m.train()
                opt.zero_grad(set_to_none=True)
                if len(x)==B and os.getenv('GRAPH','1')=='1':
                    if k not in graphs:graphs[k]=capture(k,m,u,y,x,t,p)
                    nat,*terms=graphs[k](x,t,p)
                else:
                    nat,*terms=backward(k,m,u,y,x,t,p)
                norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if step in [0,9] or (step+1)%100==0:
                    change=(m.readout.weight-m0.readout.weight).norm().item()
                    assert change>0
                    print(time.ctime(),k,epoch+1,step+1,'natural,mono,dir,select,grad,change',
                          [v.item() for v in [nat,*terms,norm]],change)
                if step+1 in (500,2000): save(m.state_dict(),f'{k}-step{step+1}.pt')
            step+=1
            if step in (1,10) or step%100==0: checkpoint()
        with torch.no_grad():
            for k,(m,opt) in models.items():
                m.eval()
                total=0.
                for a,b in zip(vu.split(B),vy.split(B)):
                    pred=m(a,b[:,0])['angles']
                    total+=(pred[:,1:]-b[:,1:]).abs().rad2deg().sum().item()
                score=total/(len(vu)*499*20)
                print(time.ctime(),k,epoch+1,step,'val/mae_deg',score)
                with open(k+'.jsonl','a') as f:
                    print(json.dumps(dict(epoch=epoch+1,step=step,**{'val/mae_deg':score})),file=f)
                if score<best[k]:
                    best[k]=score
                    save(m.state_dict(),k+'-best.pt')
                if epoch+1 in (1,20,30,50):
                    save(m.state_dict(),f'{k}-epoch{epoch+1}.pt')
        checkpoint()
    print('completed',step,best)
if __name__=='__main__': main()
