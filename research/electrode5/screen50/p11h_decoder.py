import os,sys,subprocess as sp
from pathlib import Path
import torch as t
from tracking import model896,load
from base import save
seed=sys.argv[1]
root=Path('P11/H')/seed
cache=root/'features'
cache.mkdir(exist_ok=True)
os.environ['P11_CACHE']=str(cache)
os.environ['P11_SEED']=seed
net,_=model896()
state=t.load(next((root/'checkpoints').glob('best*.ckpt')),map_location='cpu',weights_only=False)['state_dict']
net.encoder.load_state_dict({k[14:]:v for k,v in state.items() if k.startswith('model.encoder.')})
with t.no_grad():
    for split in ['train','val']:
        n=load(f'glmd/{split}0.count')
        for j in range(0,n,32):
            f=cache/f'{split}{j:06}.pt'
            if not f.exists():
                x,y=load(Path('P6B/raw')/f.name)
                u=net.encode_drives(x.cuda()).cpu()
                assert u.shape==(len(y),500,40) and t.isfinite(u).all()
                save(t.cat([u,y],2),f)
        for rank in (0,1):
            save(n,cache/f'{split}{rank}.count')
        print(split,n)
del net
t.cuda.empty_cache()
def launch(cmd,gpu):
    gpu=os.environ.get('CUDA_VISIBLE_DEVICES','0,1').split(',')[gpu]
    return sp.Popen([sys.executable,'-u',*cmd],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=open(root/(cmd[-1]+'.log'),'a'),stderr=sp.STDOUT)
a=launch(['gltrain.py','B1'],1)
b=launch(['gltrain.py','GLMD'],0)
codes=[a.wait(),b.wait()]
assert codes==[0,0],codes
for sub in (cache,cache/'B1'):
    assert load(sub/'last.pt')['epoch']==50
assert launch(['p6b.py','FT1'],0).wait()==0
assert load(root/'FT1/last.pt')['epoch']==15
sp.run(['flock','P11/H/eval.lock',sys.executable,'-u','p11h_eval.py',seed],check=True)
