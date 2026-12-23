import sys
sys.path[:0] = ['../e2e896','../']
from tracking import model896,net,load,save
from pathlib import Path
import torch as t

root=Path('formal_reach')
steps=1000 if '--1000' in sys.argv else 500 if '--500' in sys.argv else 300 if '--300' in sys.argv else 100
long_run=steps>100
audit=Path(f'drive_{steps}' if long_run else 'drive_audit')
audit.mkdir(exist_ok=True)

def run(rank,barrier):
    t.set_num_threads(1)
    t.cuda.set_device(rank)
    q=t.stack([s[4] for s in load(root/'states.pt')[rank::2]]).cuda()
    for name in ['896','C1','C3','C0']:
        m=model896()[0] if name=='896' else net()
        if name in ['C1','C3']:
            m.decoder.load_state_dict(load(name+'-best.pt'))
        dec=m.cuda().eval().requires_grad_(False).decoder
        cache=load(root/f'{name}-{rank}-base.pt')
        u=cache['u'].cuda()
        # Recover the warm-up from the original state windows.
        import json
        stats=model896()[1] if name=='896' else json.loads(Path('../gru/normalization.json').read_text())
        x=t.stack([s[3] for s in load(root/'states.pt')[rank::2]]).cuda()
        x=(x-t.tensor(stats['mean'],device='cuda').float())/t.tensor(stats['std'],device='cuda').float()
        x=x[:,-4200-m.history_samples:].transpose(1,2).contiguous()
        full=t.cat([m._encode_windows(v) for v in x.split(5)])
        t.testing.assert_close(full[:,60:],u)
        warm=dec(full[:,:61],q)
        for joint in ([2,9,13,17] if '--five' in sys.argv else [5]):
            for n in [10,20,50,100]:
                check(name,rank,n,dec,u,warm,cache['ref'].cuda(),joint)
        barrier.wait()

def check(name,rank,n,dec,u,warm,ref,joint):
    if joint!=5:
        assert steps==500
        dest=Path('D456')/str(joint)
        dest.mkdir(parents=True,exist_ok=True)
    else:
        dest=audit
    old=load(root/f'{name}-{rank}-{n}-0.pt')
    i=t.arange(2000,device='cuda')//40
    assert t.equal(old['state'],(2*i+rank).cpu())
    target=old['target'].cuda()
    base=u[i,:n]
    q,h=warm['angles'][i,-1],warm['final_hidden'][i]
    def predict(v,end):
        return dec(t.cat([v,u[i,n:end]],1),q,hidden=h)['angles'].rad2deg()
    other=t.tensor([j for j in range(20) if j!=joint],device='cuda')
    lo=t.tensor([-90]*4+[-45,-45,-20,-30]*4,device='cuda')
    hi=t.tensor([100]*4+[45,110,120,90]*4,device='cuda')
    t.manual_seed(42000+rank*10000+n*50)
    v=(base+.03*t.randn_like(base)).clamp(0,1).requires_grad_()
    opt=t.optim.Adam([v],lr=.015,capturable=True)
    best=t.full_like(target,float('inf'),dtype=t.float)
    chosen=base.clone()
    metrics=t.empty(4,len(i),device='cuda')
    def step():
        before=v.detach().clone()
        y=predict(v,n+1)
        d=y-ref[i,:n+1]
        e=v-base
        loss=((d[:,-1,joint]-target).square()+.5*d[:,1:,other].square().mean((1,2))
              +10*e.square().mean((1,2))+5*e.diff(dim=1).square().mean((1,2))
              +((lo-y).relu()+(y-hi).relu()).square().mean((1,2)))
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
        with t.no_grad():
            chosen.copy_(t.where((loss<best)[:,None,None],before,chosen))
            best.copy_(t.minimum(loss,best))
            v.clamp_(0,1)
            v.copy_(base+(v-base).clamp(-.25,.25))
            metrics.copy_(t.stack([loss,best,v.grad.flatten(1).norm(dim=1),(v-before).flatten(1).norm(dim=1)]))
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        trace=[]
        for _ in range(3):
            step()
            trace.append(metrics.clone())
        g=t.cuda.CUDAGraph()
        with t.cuda.graph(g,stream=stream):
            step()
        errors=[]
        points=[25,*range(50,steps+1,50)] if long_run else [50,100]
        records=[]
        for k in range(3,points[-1]+1):
            if long_run and k==steps:
                # Evaluate the last iterate without taking another Adam step.
                assert int(opt.state[v]['step'])==steps
                y=predict(v.detach(),n+1)
                d=y-ref[i,:n+1]
                e=v.detach()-base
                loss=((d[:,-1,joint]-target).square()+.5*d[:,1:,other].square().mean((1,2))
                      +10*e.square().mean((1,2))+5*e.diff(dim=1).square().mean((1,2))
                      +((lo-y).relu()+(y-hi).relu()).square().mean((1,2)))
                chosen.copy_(t.where((loss<best)[:,None,None],v.detach(),chosen))
                best.copy_(t.minimum(loss,best))
            else:
                g.replay()
                trace.append(metrics.clone())
            if k in points:
                assert int(opt.state[v]['step'])==min(k+1,steps)
                d=predict(chosen,n+51)-ref[i,:n+51]
                errors.append((d[:,n,joint]-target).abs())
                records.append(t.stack([best,errors[-1],d[:,1:n+1,other].square().mean((1,2)).sqrt()]))
                if k==50:
                    diff=[float((val-old[key].cuda()).abs().max()) for key,val in
                          [('loss',best),('edit',chosen-base),('delta',d)]]
        trace=t.stack(trace).cpu()
        assert t.isfinite(trace).all() and all(p.grad is None for p in dec.parameters())
        if long_run:
            records=t.stack(records).cpu()
            assert (joint!=5 or max(diff)==0) and t.isfinite(records).all() and t.isfinite(d).all()
            assert (chosen-base).abs().max()<=.250001 and chosen.min()>=0 and chosen.max()<=1
            save(dict(points=points,records=records,state=old['state'],target=old['target'],
                      loss=best.cpu(),edit=(chosen-base).cpu(),delta=d.cpu()),dest/f'{name}-{rank}-{n}.pt')
            print(name,rank,n,steps,joint,flush=True)
            return
        save(dict(trace=trace,errors=t.stack(errors).cpu(),diff=diff,target=target.cpu()),audit/f'{name}-{rank}-{n}.pt')
        print(name,rank,n,diff,flush=True)

if __name__=='__main__':
    t.multiprocessing.spawn(run,args=(t.multiprocessing.get_context('spawn').Barrier(2),),nprocs=2)
