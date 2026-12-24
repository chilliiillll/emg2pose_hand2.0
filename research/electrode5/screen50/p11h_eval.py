import os,sys,subprocess as sp
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
sys.path[:0]=['../e2e896','..','P6/upstream']
from p6b_control import *
from tracking import model896
from gltrain import GRU512
t.set_grad_enabled(False)
t.set_num_threads(10)
seed=sys.argv[1]
root=Path('P11/H')/seed
run=Path('P6B/run.LGeDBpTX')
for name in ['FT1','B1']:
    dest=root/name
    dest.mkdir(parents=True,exist_ok=True)
    net,stats=model896()
    if name=='FT1':
        net.decoder=Decoder().cuda()
        net.load_state_dict(load((run if seed=='42' else root)/name/'best.pt')['model'])
        W=t.cat([t.zeros(256,20,device='cuda'),t.block_diag(*net.decoder.out_w.unbind())])
    else:
        if seed!='42':
            state=t.load(next((root/'checkpoints').glob('best*.ckpt')),map_location='cpu',weights_only=False)['state_dict']
            net.encoder.load_state_dict({k[14:]:v for k,v in state.items() if k.startswith('model.encoder.')})
        net.decoder=GRU512().cuda()
        net.decoder.load_state_dict(load((Path('glmd') if seed=='42' else root/'features')/'B1/best.pt')['model'])
        W=net.decoder.head.weight.T
    net.eval()
    save(net.decoder.state_dict(),dest/'decoder.pt')
    for split in ['train','test']:
        info,x,q=load('P7/'+split+'.pt')
        u=t.cat([drives(net,z.cuda(),stats,211) for z in x.split(8)])
        s=q.cuda(),u.new_zeros(len(q),len(W))
        states=[]
        for v in u.unbind(1):
            s=step(net.decoder,s,v)
            states.append(s)
        if split=='train':
            A=t.cat([v[1] for v in states[60:]]).double().var(0).clamp_min(1e-10)[:,None]*W.double()
            save((A@t.linalg.pinv(W.double().T@A)).float().T.cpu(),dest/'C.pt')
        else:
            save((u.cpu(),q),dest/'test.pt')
            truth=load('P10/truth.pt')[:,1:]
            err=(t.stack([v[0] for v in states[:161]],1).cpu()-truth).abs().rad2deg().mean((1,2))
            print(seed,name,'P7 MAE',err.mean().item())
            pd.DataFrame(info).assign(mae=err.numpy()).to_csv(dest/'tracking.csv',index=False)
for mode in ['new','reset']:
    sp.run([sys.executable,'p11_control.py',mode,seed],check=True)
rows=[]
for s in ['42','43','44']:
    for n in ['B1','FT1']:
        folder=root.parent/s/n
        if not (folder/'tracking.csv').exists():continue
        for file in folder.glob(n+'_*.csv'):
            d=pd.read_csv(file)
            summary=d.groupby('mode')[['dual','success','spill','cost']].mean().reset_index()
            rows.append(summary.assign(model=n,seed=s,mae=pd.read_csv(folder/'tracking.csv').mae.mean()))
pd.concat(rows).to_csv(root.parent/'seeds.csv',index=False)
