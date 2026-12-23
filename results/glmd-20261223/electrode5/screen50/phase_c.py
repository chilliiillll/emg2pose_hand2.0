import sys
import time
import math
import pandas as pd
import torch as t

if __name__ == "__main__":
    t.cuda.set_device(int(sys.argv[2]))
    from control46 import m, out, tick, initial, u, load, meta, device
    dest = out / sys.argv[1]
    dest.mkdir(exist_ok=True)
    std = load(out/'scale.pt').to(device)[316:].reshape(5,106)


def inverse(model, scale, finger, error, ridge=1e-6):
    # Exact pre-clamp MCP Jacobian in standardized local coordinates.
    j = model.out_w[finger,:,2 if finger==0 else 1] * scale[finger]
    z = error[:,None] * j / (j.square().sum() + ridge)
    z = z / (z.norm(dim=1,keepdim=True)/3).clamp_min(1)
    return t.nn.functional.pad(z*scale[finger], (106*finger,106*(4-finger)))


def online(state, natural, v, finger, delta):
    natural = tick(natural,v)
    tentative = tick(state,v)
    k = 4*finger+1 if finger else 2
    error = natural[0][:,k]+delta-tentative[0][:,k]
    dl = inverse(m,std,finger,error)
    return tick(state,v,dl=dl), natural


def report(rows, keys):
    df = pd.concat(rows,ignore_index=True)
    assert df.select_dtypes('number').notna().all().all()
    df.to_csv(dest/'cases.csv',index=False)
    df.groupby(keys+['case']).mean(numeric_only=True).to_csv(dest/'summary.csv')


@t.no_grad()
def g9():
    rows = []
    amps = t.tensor([-30,-20,-10,-5,5,10,20,30],device=device)
    idx = t.arange(200,device=device).repeat_interleave(8)
    target = amps.repeat(200)
    for f,k in enumerate([1,5,9,13,17]):
        if not f:
            k = 2
        for n in (10,20,50,100):
            s = nat = tuple(z[idx] for z in initial)
            path = []
            for j in range(n+50):
                v = u[idx,j]
                if j<n:
                    x = (j+1)/n
                    s,nat = online(s,nat,v,f,target.deg2rad()*x*x*(3-2*x))
                else:
                    s,nat = tick(s,v),tick(nat,v)
                path.append((s[0]-nat[0]).rad2deg())
            d = t.stack(path,1)
            err = (d[:,n-1,k]-target).abs()
            spill = d[:,:n,[i for i in range(20) if i!=k]].square().mean((1,2)).sqrt()
            data = t.stack([target,err,(err<=.5).float(),spill,100*d[:,-1,k]/target],1)
            a = pd.DataFrame(data.cpu().numpy(),columns=['target','error','hit','spill','retained500'])
            a['joint'],a['frames'] = k,n
            a['case'] = ['original']*800+['heldout']*800
            a['id'] = idx.cpu().numpy()
            rows.append(a)
            print(k,n,a.hit.mean(),flush=True)
    report(rows,['joint','frames','target'])
    s = nat = tuple(z[:1] for z in initial)
    times = []
    delta = target[:1].deg2rad()
    for j in range(150):
        t.cuda.synchronize()
        start = time.perf_counter()
        s,nat = online(s,nat,u[:1,j],1,delta)
        t.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000)
    pd.Series(times[20:]).describe(percentiles=[.5,.95,.99]).to_csv(dest/'latency.csv')


if __name__ == "__main__" and sys.argv[1]=='G9':
    g9()
