import numpy as np, torch
from torch.nn.utils.rnn import pad_sequence
from scripts.p0_common import FLEXION
def observed(cache):
    """Keep only the shared, held-out runs. Empty recordings have no arrays."""
    import json
    manifest = json.loads((cache/'drives/manifest.json').read_text())
    for e in manifest['entries']:
        if e['fold'] != 'score':
            continue
        with np.load(cache/'drives'/("%04d.npz" % e['id'])) as z:
            lengths = z['lengths']
            if not len(lengths):
                continue
            for u,q,b in zip(*(np.split(z[k], np.cumsum(lengths)[:-1]) for k in ('drive','truth','gru'))):
                if len(q)>20:
                    yield e['filename'],u,q,b


@torch.inference_mode()
def snapshots(decoder, runs, device):
    """Recover each model's hidden state at anchors 10,60,110,..."""
    states = {}
    order = sorted(range(len(runs)), key=lambda i:len(runs[i][1]))
    for j in range(0,len(order),64):
        ids = order[j:j+64]
        u = pad_sequence([torch.as_tensor(runs[i][1]) for i in ids],batch_first=True).to(device)
        pose = torch.tensor(np.stack([runs[i][2][0] for i in ids]),device=device)
        kw, v, left = {}, None, 0
        for t in range(10, u.size(1)-10,50):
            out = decoder(u[:,left:t+1], pose, v, **kw)
            pose, v = out['angles'][:,-1], out['velocities'][:,-1]
            kw = {'hidden':out['final_hidden']}
            if 'final_drive_history' in out:
                kw['drive_history'] = out['final_drive_history']
            cpu = [item.detach().cpu().clone() for item in (pose,v,*kw.values())]
            for k,i in enumerate(ids):
                if t+10 < len(runs[i][1]):
                    states[i,t] = tuple(a[k] for a in cpu)
            left = t
    return states


