"""P6-B matched fine tuning from normalized raw EMG."""
import sys
import os
import time
import json
import hashlib
from pathlib import Path
import torch as t
from tracking import model896
from gltrain import GLMD
from base import load, save
from emg2pose.constants import LANDMARKS
from emg2pose.kinematics import TorchHandModel, load_default_hand_model, forward_kinematics

job = sys.argv[1]
continuation=os.getenv("P12_CONTINUE")=="1"
if continuation and job=='FT2':
    import fcntl
    lock=open('P12/FT2.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    completed=Path('P12/FT2/last.pt')
    if completed.exists():
        previous=load(completed)
        if previous['epoch']>=25 and 'next_step' not in previous:
            print('FT2 already complete')
            sys.exit(0)
t.cuda.set_device(0 if continuation else {'FT1':0,'FT2':1}[job])
seed=int(os.getenv("P11_SEED","42"))
t.manual_seed(seed)
t.set_num_threads(2)
root = Path('P6B')
cache=Path(os.getenv("P11_CACHE","glmd"))
dest = (cache.parent if "P11_CACHE" in os.environ else root/os.getenv('P6B_RUN',''))/job
if continuation:
    assert job in ('FT1','FT2') and seed==42 and 'P11_CACHE' not in os.environ
    dest=Path('P12')/job
dest.mkdir(parents=True,exist_ok=True)
weight = 0.01 if job=='FT2' else 0.
model, stats = model896()
enc = model.encoder.requires_grad_(False)
model.decoder = GLMD().cuda()
locked = Path('glmd/evaluation/locked.pt')
if "P11_CACHE" in os.environ:
    assert job=='FT1'
    locked=cache/'best.pt'
    state=t.load(next((cache.parent/'checkpoints').glob('best*.ckpt')),map_location='cpu',weights_only=False)['state_dict']
    enc.load_state_dict({k.removeprefix('model.encoder.'):v for k,v in state.items() if k.startswith('model.encoder.')})
else:
    assert hashlib.sha256(locked.read_bytes()).hexdigest()=='53c2d2e7e573016607cd7d23bac7afce7d948dc6274005da0e215e8848f7f9fa'
model.decoder.load_state_dict(load(locked)['model'])
for layer in (enc.blocks[-1], enc.final_norm, enc.shared_head):
    layer.requires_grad_(True)
front = [p for p in enc.parameters() if p.requires_grad]
dec = list(model.decoder.parameters())
opt = t.optim.AdamW([dict(params=front,lr=1e-5),dict(params=dec,lr=3e-5)],
                    weight_decay=1e-4,fused=True)
hand = TorchHandModel(load_default_hand_model()).cuda().requires_grad_(False)
tips = [lm.index for lm in LANDMARKS if 'fingertip' in lm.groups]
assert len(tips)==5

def fingertip(q):
    return forward_kinematics(q[:,::2].transpose(1,2),hand)[:,:,tips]

def batch(split,start):
    path = root/'raw'/f'{split}{start:06}.pt'
    while not path.exists():
        if (root/'data.status').read_text().strip()!='running':
            raise FileNotFoundError(path)
        time.sleep(2)
    return [x.cuda() for x in load(path)]

def inputs(x,y):
    return t.cat([model.encode_drives(x),y],2)

x,y = batch('train',0)
model.eval()
with t.no_grad():
    sample = inputs(x,y)
    ref = load(cache/'train000000.pt').cuda()
    t.testing.assert_close(sample,ref,atol=2e-5,rtol=2e-5)
    print('initial max difference',float((sample-ref).abs().max()),'weight',weight)
digest = hashlib.sha256()
for tensor in model.state_dict().values():
    digest.update(tensor.cpu().numpy().tobytes())
print('init',digest.hexdigest(),'trainable',sum(p.numel() for p in front),sum(p.numel() for p in dec))
best, first = float('inf'),1
resume_step=0
resume=dest/'last.pt'
if continuation and not resume.exists():
    resume=root/'run.LGeDBpTX'/job/'last.pt'
    assert load(resume)['epoch']==15
if resume.exists():
    ck=load(resume)
    assert ck['init']==digest.hexdigest() and ck['weight']==weight
    model.load_state_dict(ck['model'])
    opt.load_state_dict(ck['optimizer'])
    best,first=ck['best'],ck['epoch']+1
    if 'next_step' in ck:
        first=ck['epoch']
        resume_step=ck['next_step']
        print('resuming',first,resume_step)

# Capture only the fixed-size decoder. Include gradients through Drive inputs.
model.decoder.train()
sample.requires_grad_(True)
def check():
    opt.zero_grad(set_to_none=True)
    sample.grad=None
    yhat=model.decoder(sample)
    (yhat-sample[:,1:,40:].detach()).abs().mean().backward()
    return yhat.detach().clone(),sample.grad.clone()
expected=check()
t.cuda.make_graphed_callables(model.decoder,(sample,),num_warmup_iters=2)
t.testing.assert_close(check(),expected,rtol=1e-4,atol=1e-6)
print('graph verified')
(dest/'ready').touch()
train_n=load(cache/'train0.count')
val_n=load(cache/'val0.count')
for epoch in range(first,26 if continuation else 16):
    model.eval()
    model.decoder.train()
    enc.blocks[-1].train()
    t.manual_seed(seed+epoch)
    if epoch==first and resume_step:
        t.set_rng_state(ck['cpu_rng'])
        t.cuda.set_rng_state(ck['cuda_rng'])
    gen=t.Generator().manual_seed(seed+epoch)
    size=100 if epoch==1 else train_n//32
    starts=[j+i for j in range(0,train_n//32,size)
            for i in t.randperm(min(size,train_n//32-j),generator=gen).tolist()]
    # Fixed graph shape, mask the padded last batch.
    if train_n%32:
        starts.append(train_n//32)
    for i,j in enumerate(starts):
        if epoch==first and i<resume_step:
            continue
        x,y=batch('train',j*32)
        n=len(x)
        if n<32:
            x,y=[t.cat([z,z[:1].expand(32-n,-1,-1)]) for z in (x,y)]
        opt.zero_grad(set_to_none=True)
        pred=model.decoder(inputs(x,y))[:n]
        truth=y[:n,1:]
        angle=(pred-truth).abs().mean()
        loss=angle
        if weight:
            tip=(fingertip(pred)-fingertip(truth)).norm(dim=-1).mean()
            if i==0:
                grad=t.autograd.grad(tip,pred,retain_graph=True)[0]
                assert t.isfinite(grad).all() and grad.norm()>0
                print('tip mm',float(tip.detach()),'gradient',float(grad.norm()))
            loss=loss+weight*tip
        loss.backward()
        if i==0:
            for layer in (enc.blocks[-1],enc.final_norm,enc.shared_head,model.decoder.global_cell):
                assert any(p.grad is not None and p.grad.norm()>0 for p in layer.parameters())
            assert model.decoder.input_w.grad.norm()>0
            assert all(p.grad is None for p in enc.parameters() if not p.requires_grad)
        norm=t.nn.utils.clip_grad_norm_(front+dec,1.,error_if_nonfinite=True)
        opt.step()
        if i==49 or (i+1)%250==0 or i+1==len(starts):
            save(dict(model=model.state_dict(),optimizer=opt.state_dict(),best=best,
                      init=digest.hexdigest(),weight=weight,epoch=epoch,next_step=i+1,
                      cpu_rng=t.get_rng_state(),cuda_rng=t.cuda.get_rng_state()),dest/'last.pt')
        if i%50==0 or i==1:
            print(time.ctime(),epoch,i,j,'deg',float(angle.detach().rad2deg()),'norm',float(norm),
                  'MiB',t.cuda.max_memory_allocated()//2**20)
    model.eval()
    with t.no_grad():
        total=t.zeros(2,device='cuda',dtype=t.float64)
        for j in range(0,val_n,32):
            x,y=batch('val',j)
            pred=model.decoder(inputs(x,y))
            truth=y[:,1:]
            total[0]+=(pred-truth).abs().sum()
            total[1]+=(fingertip(pred)-fingertip(truth)).norm(dim=-1).sum()
        assert t.isfinite(total).all()
        mae=float((total[0]/(val_n*499*20)).rad2deg())
        row={'epoch':epoch,'val/mae_deg':mae,'val/tip_mm':float(total[1]/(val_n*250*5)),
             'weight':weight,'init':digest.hexdigest()}
        print(row)
        if mae<best:
            best=mae
            save(dict(model=model.state_dict(),**row),dest/'best.pt')
        save(dict(model=model.state_dict(),optimizer=opt.state_dict(),best=best,**row),dest/'last.pt')
        with (dest/'metrics.jsonl').open('a') as f:
            print(json.dumps(row),file=f)
