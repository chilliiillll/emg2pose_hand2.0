from audit_drive import *
import json
t.set_num_threads(2)
out=Path('D123')
@t.no_grad()
def run_match(rank):
    t.cuda.set_device(rank)
    states=load(root/'states.pt')[rank::2]
    q=t.stack([s[4] for s in states]).cuda()
    x=t.stack([s[3] for s in states]).cuda()
    stats=json.loads(Path('../gru/normalization.json').read_text())
    z=(x-t.tensor(stats['mean'],device='cuda').float())/t.tensor(stats['std'],device='cuda').float()
    for name in (['C0'] if '--c0' in sys.argv else ['C1','C3']):
        m=net()
        if name!='C0':
            m.decoder.load_state_dict(load(name+'-best.pt'))
        m.cuda().eval()
        u=t.cat([m._encode_windows(v) for v in z[:,-4200-m.history_samples:].transpose(1,2).contiguous().split(5)])
        warm=m.decoder(u[:,:61],q)
        cache=load(root/f'{name}-{rank}-base.pt')
        t.testing.assert_close(u[:,60:],cache['u'].cuda())
        for n in (10,20,50,100):
            b=load(Path('drive_500')/f'{name}-{rank}-{n}.pt')
            i=b['state'].cuda()//2
            base=u[i,60:61+n]
            ref=cache['ref'].cuda()[i,:n+1]
            pose=warm['angles'][i,-1]
            h=warm['final_hidden'][i]
            e=b['edit'].cuda()
            target=b['target'].cuda()
            def simulate(s):
                v=(base[:,:n]+(s[:,None,None]*e).clamp(-.25,.25)).clamp(0,1)
                d=m.decoder(t.cat([v,base[:,n:]],1),pose,hidden=h)['angles'].rad2deg()-ref
                return d,v-base[:,:n]
            def error(s):
                return (simulate(s)[0][:,-1,5]-target)*target.sign()
            lo=t.zeros_like(target,dtype=t.float)
            hi=t.ones_like(lo)
            r=error(hi)
            assert (r-(b['delta'].cuda()[:,n,5]-target)*target.sign()).abs().max()<.001
            best=hi.clone()
            err=r.abs()
            for scale in [1.1,1.25,1.5,2.]:
                lo=t.where(r<0,hi,lo)
                hi=t.where(r<0,scale,hi)
                r=error(hi)
                best=t.where(r.abs()<err,hi,best)
                err=t.minimum(err,r.abs())
            for _ in range(13):
                mid=(lo+hi)/2
                r=error(mid)
                best=t.where(r.abs()<err,mid,best)
                err=t.minimum(err,r.abs())
                hi=t.where(r>=0,mid,hi)
                lo=t.where(r<0,mid,lo)
            d,edit=simulate(best)
            def rms(x):return x.square().mean((1,2)).sqrt()
            spill=rms(d[:,1:,[j for j in range(20) if j!=5]])
            fingers=rms(d[:,1:,[j for j in range(20) if j//4!=1]])
            a=t.stack([d[:,-1,5],spill,fingers,rms(edit),best],1)
            assert t.isfinite(a).all()
            save(a.cpu(),out/f'match-{name}-{rank}-{n}.pt')
            print(name,rank,n,flush=True)
if __name__=='__main__':
    t.multiprocessing.spawn(run_match,nprocs=2)
