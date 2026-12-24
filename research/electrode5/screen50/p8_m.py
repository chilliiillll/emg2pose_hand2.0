import os,sys
os.environ["CUDA_VISIBLE_DEVICES"]="GPU-2b5f8934-4ebd-a472-646a-39d6d0bf4ae4"
sys.path[:0]=['../e2e896','..','P6/upstream']
from gltrain import GLMD,GRU512,t,load,Path
P=Path('P8/extra')
class Variant(GLMD):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=='shared':
            for key in ('input_w','hidden_w','input_b','hidden_b'):
                setattr(self,key,t.nn.Parameter(getattr(self,key)[:1].detach().clone()))
        order=t.arange(20)
        if kind=='shuffle':
            order=order.view(4,5).T.flatten()
        self.register_buffer('order',order)
        self.register_buffer('inv',order.argsort())
    def tick(self,u,q,h):
        g=self.global_cell(t.cat([u,q],1),h[:,:256])
        l=h[:,256:].reshape(-1,5,106).transpose(0,1)
        z=t.cat([t.cat([g*0 if self.kind=='cut' else g,u],1).expand(5,-1,-1),
                 q[:,self.order].reshape(-1,5,4).transpose(0,1)],2)
        r,a,n=t.baddbmm(self.input_b,z,self.input_w.expand(5,-1,-1)).chunk(3,2)
        s,b,m=t.baddbmm(self.hidden_b,l,self.hidden_w.expand(5,-1,-1)).chunk(3,2)
        l=t.lerp((n+(r+s).sigmoid()*m).tanh(),l,(a+b).sigmoid())
        y=t.baddbmm(self.out_b,l,self.out_w).transpose(0,1).reshape(-1,20)
        return y[:,self.inv],t.cat([g,l.transpose(0,1).flatten(1)],1)
    def forward(self,x):
        q=x[:,0,40:]
        h=q.new_zeros(len(q),786)
        ys=[]
        for u in x[:,:-1,:40].unbind(1):
            q,h=self.tick(u,q,h)
            ys.append(q)
        return t.stack(ys,1)

kinds=['B1','full','cut','shuffle','shared']
def make(k):
    return (GRU512() if k=='B1' else Variant(k)).cuda()
if __name__=='__main__':
    t.set_num_threads(10)
    t.backends.cuda.matmul.allow_tf32=True
    def batch(split,i):
        return t.cat([load(f'glmd/{split}{j:06}.pt') for j in range(i,i+256,32)]).cuda()
    val=batch('val',0)
    train=t.cat([batch('train',i) for i in range(0,2048,256)])
    assert train.shape==(2048,500,60)
    for seed in [42,43,44]:
        for k in kinds:
            if (P/f'{k}{seed}.pt').exists():
                load(P/f'{k}{seed}.pt')
                continue
            t.manual_seed(seed)
            net=make(k)
            opt=t.optim.AdamW(net.parameters(),lr=.002)
            t.manual_seed(seed)
            for j in range(160):
                i=t.randint(450,(256,1),device='cuda')
                x=train[t.randint(len(train),(256,1),device='cuda'),i+t.arange(51,device='cuda')]
                opt.zero_grad(set_to_none=True)
                loss=(net(x)-x[:,1:,40:]).abs().mean()
                loss.backward()
                t.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
                opt.step()
            with t.no_grad():
                err=(net(val)-val[:,1:,40:]).abs().mean().rad2deg().item()
            print(seed,k,err)
            t.save((net.state_dict(),err),P/f'{k}{seed}.pt')
