import torch, json, os, time
from pathlib import Path
from emg2pose_hand.models import CNNHand

cfg=json.loads(Path('../gru/config.json').read_text())
def net():
    m=CNNHand(**cfg['model'])
    ck=torch.load('../gru/checkpoints/best.ckpt',map_location='cpu',weights_only=False)
    m.load_state_dict({k.removeprefix('model.'):v for k,v in ck['state_dict'].items()})
    m.encoder.requires_grad_(False)
    return m.eval()

def save(obj,p):
    tmp=str(p)+'.'+str(os.getpid())+'.tmp'
    torch.save(obj,tmp)
    os.replace(tmp,p)

def load(p):
    return torch.load(p,map_location='cpu',weights_only=True)

def pace(start):
    torch.cuda.synchronize()
    time.sleep((time.perf_counter()-start)*.39)
