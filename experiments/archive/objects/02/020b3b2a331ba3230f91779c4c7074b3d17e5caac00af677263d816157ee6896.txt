from tracking import items, model896, net, load, save
from emg2pose_hand.data import valid_runs, validate_timeseries
import multiprocessing as mp
import h5py, json, numpy as np, torch, time, sys
from pathlib import Path

import os
out = Path(os.getenv('REACH_DIR','reach'))

def candidate(path):
    with h5py.File(path) as f:
        rows = validate_timeseries(f)[:]
    best = None
    for a,b in valid_runs(rows):
        q = rows['joint_angles'][a+399:b:20].astype('f')
        for t in range(130,len(q)-150,20):
            score = float(np.rad2deg(np.ptp(q[t-20:t+151],axis=0)).max())
            if np.isfinite(score) and (best is None or score < best[0]):
                anchor = a+399+20*t
                x = rows['emg'][anchor-1199-1792:anchor+3001].astype('f').copy()
                if np.isfinite(x).all():
                    best = score,str(path),int(anchor),torch.tensor(x),torch.tensor(q[t-60])
    return best

def index(rank):
    files = [r.path for r,_ in items('test')]
    np.random.default_rng(42).shuffle(files)
    with mp.get_context('fork').Pool(10) as pool:
        import heapq
        states = heapq.nsmallest(100,(s for s in pool.imap(candidate,files[rank::2]) if s),key=lambda s:s[:3])
    print(len(states))
    save(states,out/f'index{rank}.pt')

def optimize(name,rank):
    states = load(out/'states.pt')[rank::2]
    if name == '896':
        m,stats = model896()
    else:
        m = net()
        if name != 'C0':
            m.decoder.load_state_dict(load(name+'-best.pt'))
        stats = json.loads(Path('../gru/normalization.json').read_text())
    m.cuda().eval().requires_grad_(False)
    x = torch.stack([s[3] for s in states]).cuda()
    x = (x-torch.tensor(stats['mean'],device='cuda').float())/torch.tensor(stats['std'],device='cuda').float()
    x = x[:,-4200-m.history_samples:].transpose(1,2).contiguous()
    u = torch.cat([m._encode_windows(v) for v in x.split(5)])
    assert u.shape == (50,211,40),u.shape
    q = torch.stack([s[4] for s in states]).cuda()
    dec = m.decoder
    warm = dec(u[:,:61],q)
    q,h = warm['angles'][:,-1],warm['final_hidden']
    u = u[:,60:]
    def rollout(v,i):
        return dec(v,q[i],hidden=h[i])['angles'].rad2deg()
    ref = rollout(u,torch.arange(50,device='cuda'))
    save(dict(u=u.cpu(),ref=ref.cpu()),out/f'{name}-{rank}-base.pt')
    targets = torch.tensor([-1,-5,-10,-20,-30,1,5,10,20,30],device='cuda')
    other = torch.tensor([j for j in range(20) if j!=5],device='cuda')
    # Broad soft limits in degrees for flexion and abduction.
    lo = torch.tensor([-90]*4+[-45,-45,-20,-30]*4,device='cuda')
    hi = torch.tensor([100]*4+[45,110,120,90]*4,device='cuda')
    for n in (10,20,50,100):
        batch = 2000 if out.name=='formal_reach' else 512
        for start in range(0,2000,batch):
            path = out/f'{name}-{rank}-{n}-{start}.pt'
            if path.exists():
                continue
            ids = torch.arange(start,min(start+batch,2000),device='cuda')
            i = ids//40
            target = targets[ids//4%10]
            base = u[i,:n]
            torch.manual_seed(42000+rank*10000+n*50+start)
            v = (base+(.03*torch.randn_like(base)).clamp(-.25,.25)).clamp(0,1).requires_grad_()
            opt = torch.optim.Adam([v],lr=.015,capturable=True)
            best = torch.full_like(target,float('inf'),dtype=torch.float)
            chosen = base.clone()
            def update(last=False):
                y = rollout(torch.cat([v,u[i,n:n+1]],1),i)
                delta = y-ref[i,:n+1]
                edit = v-base
                rom = (lo-y).relu()+(y-hi).relu()
                loss = ((delta[:,-1,5]-target).square()
                        + .5*delta[:,1:,other].square().mean((1,2))
                        + 10*edit.square().mean((1,2))
                        + 5*edit.diff(dim=1).square().mean((1,2))
                        + rom.square().mean((1,2)))
                with torch.no_grad():
                    chosen.copy_(torch.where((loss<best)[:,None,None],v,chosen))
                    best.copy_(torch.minimum(best,loss))
                if last:
                    return
                opt.zero_grad()
                loss.sum().backward()
                opt.step()
                with torch.no_grad():
                    v.clamp_(0,1)
                    v.copy_(base+(v-base).clamp(-.25,.25))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    update()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    update()
                for _ in range(47):
                    tick = time.perf_counter()
                    graph.replay()
                    stream.synchronize()
                    time.sleep(.27*(time.perf_counter()-tick))
                update(True)
                stream.synchronize()
                del graph
            assert int(opt.state[v]['step'])==50
            d = rollout(torch.cat([chosen,u[i,n:n+51]],1),i)-ref[i,:n+51]
            assert torch.isfinite(d).all() and torch.isfinite(best).all()
            save(dict(state=(2*i+rank).cpu(),target=target.cpu(),loss=best.cpu(),
                      delta=d.cpu(),edit=(chosen-base).cpu()),path)
            print(time.ctime(),n,start,len(i),float((d[:,n,5]-target).abs().mean()))

if __name__=='__main__':
    name,rank = sys.argv[1],int(sys.argv[2])
    if name=='index':
        index(rank)
    elif name=='merge':
        states = sorted(load(out/'index0.pt')+load(out/'index1.pt'),key=lambda s:s[:3])[:100]
        assert len(set(s[1] for s in states))==100
        print('max excursion deg',states[-1][0])
        save(states,out/'states.pt')
    else:
        optimize(name,rank)
