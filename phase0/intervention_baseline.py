"""Save frozen 100 Hz trajectories, drives and true decoder states for validation interventions."""
import json
import os
import h5py
import numpy as np
import torch
from intervention_data import B_RUN, BC_RUN, OUT, digest, prepare, save_json
from emg2pose_hand.training import HandModule

MODELS = {"B97": B_RUN, "BC88": BC_RUN}

def load(name):
    run=MODELS[name]
    ck=run/"checkpoints/best.ckpt"
    sha=digest(ck)
    assert sha == json.loads((run/"test_5s_table5/comparison.json").read_text())["sha256"]
    m=HandModule.load_from_checkpoint(str(ck),map_location="cpu")
    return m.model.requires_grad_(False).cuda().eval(), [torch.as_tensor(m.stats[k],dtype=torch.float32,device="cuda") for k in ("mean","std")], sha

def decode(dec,u,q,h=None):
    if h is None:
        h=q.new_zeros((len(q),dec.cell.hidden_size))
    qs,hs=[q],[h]
    for drive in u.unbind(1):
        h=dec.cell(torch.cat([drive,q],-1),h)
        q=dec.readout(h)
        qs.append(q);hs.append(h)
    return torch.stack(qs,1),torch.stack(hs,1)

@torch.inference_mode()
def main():
    prepare()
    man=json.loads((OUT/"windows.json").read_text())
    for name in MODELS:
        model,(mean,std),sha=load(name)
        assert model.decoder_type=="gru" and model.output_stride==20
        source_key=digest(OUT/"windows.json")[:12]+"_"+sha[:12]+"_"+digest(__file__ if hasattr(__file__,'read_bytes') else __import__('pathlib').Path(__file__))[:12]
        dest=OUT/(name+"_"+source_key)
        dest.mkdir(exist_ok=True)
        names=man["windows"]
        with h5py.File(OUT/"windows.h5") as raw:
            for first in range(0,len(names),8):
                ids=[r["index"] for r in names[first:first+8] if not (dest/f'{r["index"]:04d}.npz').exists()]
                if ids:
                    emg=torch.as_tensor(np.stack([raw[str(i)]["emg"][:] for i in ids]),device="cuda")
                    truth=torch.as_tensor(np.stack([raw[str(i)]["q"][:] for i in ids]),device="cuda")
                    x=((emg-mean)/std).transpose(1,2).contiguous()
                    normal=model(x,truth[:,0])
                    u=normal["activations"]
                    q,h=decode(model.decoder,u[:,:-1],truth[:,0])
                    torch.testing.assert_close(q,normal["angles"],atol=2e-5,rtol=2e-5)
                    vals={"u":u,"q":q,"h":h}
                    if name=="B97":
                        vals["emg_zero"]=model(torch.zeros_like(x),truth[:,0])["angles"]
                        vals["emg_reverse"]=model(x.flip(-1),truth[:,0])["angles"]
                    arrays={k:v.cpu().numpy() for k,v in vals.items()}
                    assert all(np.isfinite(a).all() for a in arrays.values())
                    for j,i in enumerate(ids):
                        p=dest/f"{i:04d}.npz"
                        with p.with_suffix(".tmp").open("wb") as f:
                            np.savez(f,**{k:a[j] for k,a in arrays.items()})
                        os.replace(p.with_suffix(".tmp"),p)
                save_json(OUT/"baseline_progress.json",dict(model=name,done=min(first+8,len(names)),total=len(names)))
        save_json(OUT/(name+"_baseline.json"),dict(directory=dest.name,checkpoint_sha256=sha,windows=len(names),native_hz=100))
        print(name,len(names),"baseline windows complete",flush=True)

if __name__=="__main__":
    from pathlib import Path
    torch.set_num_threads(1)
    main()
