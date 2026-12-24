import os,sys,time,math,json
from pathlib import Path
import torch as t
from torch import nn,distributed as dist
from base import load,save
cache=Path(os.getenv('P11_CACHE','glmd'))
seed=int(os.getenv('P11_SEED','42'))
b1=sys.argv[1:2]==['B1']
p=cache/'B1' if b1 else cache
p.mkdir(exist_ok=True)
rank=int(os.getenv('LOCAL_RANK','0'))
world=int(os.getenv('WORLD_SIZE','1'))
B=256
bs=B//world
class GLMD(nn.Module):
    def __init__(self):
        super().__init__()
        self.global_cell=nn.GRUCell(60,256)
        for name,n,k in [('input',300,318),('hidden',106,318),('out',106,4)]:
            w=nn.Parameter(t.empty(5,n,k))
            b=nn.Parameter(t.empty(5,1,k))
            nn.init.uniform_(w,-106**-.5,106**-.5)
            nn.init.uniform_(b,-106**-.5,106**-.5)
            setattr(self,name+'_w',w)
            setattr(self,name+'_b',b)
    def forward(self,x):
        q=x[:,0,40:]
        h=q.new_zeros(len(q),256)
        l=q.new_zeros(5,len(q),106)
        ys=[]
        for u in x[:,:-1,:40].unbind(1):
            h=self.global_cell(t.cat([u,q],1),h)
            z=t.cat([t.cat([h,u],1).expand(5,-1,-1),q.view(-1,5,4).transpose(0,1)],2)
            r,a,n=t.baddbmm(self.input_b,z,self.input_w).chunk(3,2)
            s,b,m=t.baddbmm(self.hidden_b,l,self.hidden_w).chunk(3,2)
            l=t.lerp((n+(r+s).sigmoid()*m).tanh(),l,(a+b).sigmoid())
            q=t.baddbmm(self.out_b,l,self.out_w).transpose(0,1).reshape(-1,20)
            ys.append(q)
        return t.stack(ys,1)
class GRU512(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell=nn.GRUCell(60,512)
        self.head=nn.Linear(512,20)

    def forward(self,x):
        q=x[:,0,40:]
        h=q.new_zeros(len(q),512)
        ys=[]
        for v in x[:,:-1,:40].unbind(1):
            h=self.cell(t.cat([v,q],1),h)
            q=self.head(h)
            ys.append(q)
        return t.stack(ys,1)

def dataset(split,bench):
    p=cache
    if bench:
        return t.cat([load(p/f'train{i:06}.pt') for i in range(0,B,32)]).cuda()
    n=load(p/f'{split}0.count')
    assert n==load(p/f'{split}1.count')
    data=t.empty(n,500,60,device='cuda')
    for i in range(0,n,32):data[i:i+32].copy_(load(p/f'{split}{i:06}.pt'))
    return data
def capture(net, sample):
    # Capture before DDP installs reduction hooks. Keep optimizer and validation eager.
    def reference():
        net.zero_grad(set_to_none=True)
        y=net(sample)
        (y-sample[:,1:,40:]).abs().mean().backward()
        return [v.detach().clone() for v in [y,*(p.grad for p in net.parameters())]]
    expected=reference()
    net.zero_grad(set_to_none=True)
    t.cuda.make_graphed_callables(net,(sample,),num_warmup_iters=3)
    actual=reference()
    for x,y in zip(expected,actual):
        t.testing.assert_close(x,y,rtol=1e-5,atol=1e-7)
    net.zero_grad(set_to_none=True)
    print('graph verified',rank,'max difference',max(float((x-y).abs().max()) for x,y in zip(expected,actual)),flush=True)

def main():
    bench=sys.argv[1]=='bench'
    t.cuda.set_device(rank)
    t.manual_seed(seed)
    t.backends.cuda.matmul.allow_tf32=True
    if world>1:dist.init_process_group('nccl',init_method=os.getenv('GL_INIT','env://'),rank=rank,world_size=world)
    train=dataset('train',bench)
    if not bench:val=dataset('val',False)
    if b1 and os.getenv('GL_READY'):
        Path(os.environ['GL_READY']).touch()
    net=(GRU512() if b1 else GLMD()).cuda()
    count=sum(x.numel() for x in net.parameters())
    assert count==(891924 if b1 else 895084),count
    if not rank:print('parameters',count,'world',world,'batch',B,'windows',len(train),flush=True)
    opt=t.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001,fused=True)
    best=math.inf
    first=1
    if not bench and (p/'last.pt').exists():
        state=load(p/'last.pt')
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        best=state['best']
        first=state['epoch']+1
        assert state['updates']==(first-1)*(len(train)//B)
        assert all(int(v['step'])==state['updates'] for v in opt.state.values())
        assert opt.param_groups[0]['lr']==.0003
        if not rank:print('resume',first,'updates',state['updates'],flush=True)
    graph=os.getenv('GL_GRAPH','1')=='1'
    if graph:capture(net,train[:bs].clone())
    model=nn.parallel.DistributedDataParallel(net,device_ids=[rank],static_graph=True) if world>1 else net
    for epoch in range(first,51):
        perm=t.randperm(len(train),generator=t.Generator().manual_seed(seed+epoch))
        batches=perm[:len(train)//B*B].view(-1,world,bs)[:,rank].cuda()
        if bench:batches=batches.repeat(12,1)
        for k,idx in enumerate(batches):
            tick=time.perf_counter()
            if k==3:
                if world>1:dist.barrier()
                t.cuda.synchronize()
                start=time.perf_counter()
            x=train[idx]
            opt.zero_grad(set_to_none=True)
            y=model(x)
            loss=(y-x[:,1:,40:]).abs().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if graph and not bench and not b1:
                t.cuda.synchronize()
                time.sleep(.32*(time.perf_counter()-tick))
            if not bench and k%50==0 and not rank:print(time.ctime(),epoch,k,float(loss.detach().rad2deg()),flush=True)
        t.cuda.synchronize()
        if world>1:dist.barrier()
        speed=(len(batches)-3)*B/(time.perf_counter()-start)
        if bench:
            if not rank:print('bench',world,speed,'windows/s',float(loss.detach()),flush=True)
            break
        net.eval()
        with t.no_grad():
            total=t.zeros(2,device='cuda',dtype=t.float64)
            for x in val[rank::world].split(bs):
                err=(net(x)-x[:,1:,40:]).abs()
                total[0]+=err.sum()
                total[1]+=err.numel()
            if world>1:dist.all_reduce(total)
            mae=float((total[0]/total[1]).rad2deg())
        assert math.isfinite(mae)
        net.train()
        if not rank:
            row={'epoch':epoch,'val/mae_deg':mae,'windows_s':speed,'updates':epoch*len(batches)}
            row['rank0_peak_allocated_bytes']=t.cuda.max_memory_allocated()
            row['cuda_graph']=graph
            print(row,flush=True)
            if mae<best:
                best=mae
                save(dict(model=net.state_dict(),**row),p/'best.pt')
            save(dict(model=net.state_dict(),optimizer=opt.state_dict(),best=best,**row),p/'last.pt')
            with (p/'metrics.jsonl').open('a') as f:print(json.dumps(row),file=f)
    if world>1:dist.destroy_process_group()
if __name__=='__main__':main()
