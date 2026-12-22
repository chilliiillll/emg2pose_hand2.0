"""Matched interventions. Use B-match to choose identical receiver/donor IDs."""
import math

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn.utils.rnn import pad_sequence

from scripts.p0_common import motion, FAST, FLEXION, SEED, grouped
from scripts.evaluate_fusion import batches, evaluate
from emg2pose_hand.fusion import make_gate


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


def selections(runs):
    holds, extend, flex, perturb = [], [], [], []
    for i,(_,u,q,_) in enumerate(runs):
        ts = np.arange(10,len(q)-10,50)
        flags, delta = motion(q,ts)
        for t,flag,d in zip(ts,flags,delta):
            if flag == 'hold':
                holds.append((i,t))
            for donors, sign in ((extend,-1),(flex,1)):
                joint = int(FLEXION[np.argmax(sign*d[FLEXION])])
                if sign*d[joint] >= FAST:
                    donors.append(((i,t),joint))
        perturb.extend((i,t) for t in range(10,len(u)-300,100))
    def match(donors):
        pairs = []
        if not donors:
            return pairs
        tree = cKDTree(np.stack([runs[i][2][t] for (i,t),_ in donors]))
        for i,t in holds:
            _, indices = tree.query(runs[i][3][t], k=np.arange(1,min(32,len(donors))+1),
                                    distance_upper_bound=math.radians(15)*math.sqrt(20))
            for j in indices:
                if j<len(donors) and runs[donors[j][0][0]][0]!=runs[i][0]:
                    pairs.append(((i,t), *donors[j]))
                    break
        return pairs
    ext = match(extend)
    return dict(extension=ext, reverse=[(b,a,j) for a,b,j in ext], flexion=match(flex)), perturb


def state_batch(ids, states, device, copies):
    pose,v,h,*history = [torch.stack(part).to(device) for part in zip(*(states[i] for i in ids))]
    kw = dict(hidden=h.repeat(copies,1))
    if history:
        kw['drive_history'] = history[0].repeat(copies,1,1)
    return pose.repeat(copies,1),v.repeat(copies,1),kw


@torch.inference_mode()
def swap(decoder, runs, states, matches, device):
    rng = np.random.default_rng(SEED)
    rows = []
    for name,pairs in matches.items():
        for start in range(0,len(pairs),128):
            batch = pairs[start:start+128]
            ids,donors,joints = zip(*batch)
            pose,v,kw = state_batch(ids,states,device,4)
            def pick(keys,part):
                return np.stack([runs[i][part][t:t+10] for i,t in keys])
            own,donor = pick(ids,1),pick(donors,1)
            shuffled = np.stack([d[rng.permutation(10)] for d in donor])
            seq = torch.tensor(np.concatenate([own,own,donor,shuffled]),device=device)
            truth = torch.tensor(pick(ids,2),device=device)
            ref = torch.tensor(np.stack([runs[i][3][t] for i,t in ids]),device=device).repeat(4,1)
            for t in range(10):
                # Clamp the reference, including its displacement, across conditions.
                if t:
                    current = truth[:,t].repeat(4,1)
                    v,ref = (current-ref)*100,current
                out = decoder(seq[:,t:t+1].expand(-1,2,-1),ref,v,**kw)
                kw = dict(hidden=out['final_hidden'])
                if 'final_drive_history' in out:
                    kw['drive_history'] = out['final_drive_history']
            base,*changes = out['angles'][:,-1].chunk(4)
            for label,x in zip(('self','donor','shuffled'),changes):
                delta = (x-base).rad2deg().cpu().numpy()
                for (i,t),(di,dt),joint,d in zip(ids,donors,joints,delta):
                    target = float(d[joint])
                    rows.append(dict(file=runs[i][0],run=i,frame=int(t),donor_run=di,donor_frame=int(dt),
                                     joint=joint,task=name,condition=label,target_deg=target,
                                     hit=float(target<0 if name=='extension' else target>0),
                                     other_deg=float((abs(d).sum()-abs(target))/19)))
    return dict(rows=rows, summary=grouped(rows,('task','condition'),('target_deg','hit','other_deg')))


@torch.inference_mode()
def perturb(decoder,runs,states,events,device):
    rng = np.random.default_rng(SEED)
    rows = []
    for start in range(0,len(events),48):
        ids = events[start:start+48]
        joints = rng.choice(FLEXION,size=len(ids))
        pose,v,kw = state_batch(ids,states,device,3)
        idx = np.arange(len(ids))
        for k,sign in enumerate((5,-5),1):
            pose[idx+k*len(ids),joints] += math.radians(sign)
        seq,y = [torch.tensor(np.stack([runs[i][p][t:t+301] for i,t in ids]),device=device)
                 for p in (1,2)]
        base,*changes = decoder(seq.repeat(3,1,1),pose,v,**kw)['angles'].chunk(3)
        for sign,x in zip((5,-5),changes):
            for step in (10,50,100,300):
                gap = (x[:,step]-base[:,step]).abs().rad2deg()
                control = (base[:,step]-y[:,step]).abs().mean(-1).rad2deg()
                err = (x[:,step]-y[:,step]).abs().mean(-1).rad2deg()
                target = gap[idx,joints]
                vals = torch.stack((target,(gap.sum(1)-target)/19,control,err),1).cpu().tolist()
                for (i,t),j,(g,o,b,e) in zip(ids,joints,vals):
                    rows.append(dict(file=runs[i][0],run=i,frame=t,joint=int(j),sign=sign,step=step,
                                     target_gap=g,other_gap=o,base_mae=b,perturbed_mae=e))
    return dict(rows=rows,summary=grouped(rows,('sign','step'),
                                         ('target_gap','other_gap','base_mae','perturbed_mae')))


def ridge_eval(decoder, cache, entries, old, device):
    gate = make_gate()
    gate.load_state_dict(old['gate'])
    policies = {k:('ridge',k) for k in ('fixed','delay','ramp','adaptive')}
    def loader(fold):
        return batches(cache/'drives',entries,fold,24,device)
    rows = evaluate(loader,'score',decoder,None,[x.float().to(device) for x in old['ridge']],
                    {'none':('none','off'),**policies},{'ridge':(gate.eval().to(device),old['scale'])},
                    min_length=12)
    return dict(rows=rows,summary=grouped(rows,('segment',),
                [k+s for k in ('none',*policies) for s in ('','_gain','_weight')]))
