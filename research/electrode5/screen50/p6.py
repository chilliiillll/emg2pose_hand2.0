import sys,io,zipfile,pickletools,time,json
from pathlib import Path
sys.path[:0]=['../e2e896','..','P6/upstream']
import torch as t
import numpy as np
from tracking import model896,items,tr
from base import load
from gltrain import GRU512,GLMD
dest=Path('P6_aligned')
dest.mkdir(exist_ok=True)
def official():
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from emg2pose.pose_modules import StatePoseModule
    cfg=Path('P6/upstream/config')
    model=StatePoseModule(instantiate(OmegaConf.load(cfg/'network/tds.yaml')),
        instantiate(OmegaConf.load(cfg/'pose_module/decoder/lstm.yaml')),state_condition=True,predict_vel=True)
    buf=io.BytesIO()
    with zipfile.ZipFile('emg2pose_model_checkpoints/tracking_vemg2pose.ckpt') as z,zipfile.ZipFile(buf,'w') as dst:
        for key in z.namelist():
            data=z.read(key)
            if key.endswith('/data.pkl'):
                cut=next(i for o,a,i in pickletools.genops(data) if a=='loops')
                data=data[:cut]+b'u.'
            dst.writestr(key,data)
    buf.seek(0)
    state=t.load(buf,map_location='cpu',weights_only=True)['state_dict']
    model.load_state_dict({k.removeprefix('model.'):x for k,x in state.items() if k.startswith('model.')})
    assert (model.left_context,model.right_context)==(1790,0)
    return model.eval().cuda()

if __name__=='__main__' and sys.argv[1]=='check':
    print(official().__class__)
    print(model896()[0].decoder.__class__)
    print(items('test')[0])


@t.inference_mode()
def run(rank):
    t.cuda.set_device(rank)
    t.set_num_threads(2)
    records=items('test')
    train=items('train')
    assert len(records)==6167 and train
    train_users={u for r,u in train}
    assert not ({r.filename for r,u in train}&{r.filename for r,u in records})
    print('train records/users',len(train),len(train_users))
    for group in sorted({r.generalization for r,u in records}):
        users={u for r,u in records if r.generalization==group}
        print(group,len(users),'overlap',len(users&train_users))
    if rank==0:
        model=official()
    else:
        model,stats=model896()
        mean,std=[t.tensor(stats[k],dtype=t.float32,device='cuda') for k in ('mean','std')]
        b=GRU512().cuda().eval()
        b.load_state_dict(load('glmd/B1/best.pt')['model'])
        g=GLMD().cuda().eval()
        g.load_state_dict(load('glmd/evaluation/locked.pt')['model'])
    tr.LEFT=1790
    tr.STRIDE=1
    batch=[]
    def flush(i):
        p=dest/f'r{rank}_{i:05}.pt'
        meta,x,y=zip(*batch)
        if p.exists():
            assert load(p)['meta']==meta
            return
        x=t.from_numpy(np.stack(x)).cuda()
        y=t.from_numpy(np.stack(y)).cuda()
        assert x.shape[1:]==(11790,16)
        q=y[:,0]
        if rank==0:
            pred={'official':model._predict_pose(x.transpose(1,2),q).transpose(1,2)}
        else:
            emg=((x[:,:-19]-mean)/std).transpose(1,2)
            emg=t.cat([emg[:,:,:1],emg],2)
            u=model.encode_drives(emg)
            z=t.cat([u,q[:,None].expand(-1,500,-1)],2)
            def decode(m):
                return t.cat([q[:,None],m(z)],1)
            pred={'GRU256':model.decoder(u,q)['angles'],'B1':decode(b),'GLMD':decode(g)}
            # Natural tracking uses only the frozen backbone, no calibration.
            from gleval import Decoder
            backbone=Decoder().cuda().eval()
            backbone.load_state_dict(g.state_dict())
            v2=backbone(u,q)['angles']
            t.testing.assert_close(v2,pred['GLMD'],rtol=1e-5,atol=1e-5)
            pred['V2']=v2
        result=dict(meta=meta,truth=y[:,::20].contiguous().cpu())
        for k,v in pred.items():
            reference=k=='official'
            if v.size(1)!=(500 if reference else 501):
                raise ValueError(f"Unexpected time grid for {k}: {v.shape}")
            aligned=tr.sample_grid(v if reference else v[:,1:],q,reference)
            errors=(aligned-y).abs().mean(1).rad2deg()
            assert t.isfinite(errors).all()
            result[k]=(v.cpu(),errors.cpu())
        tmp=p.with_suffix('.tmp')
        t.save(result,tmp)
        tmp.replace(p)
        if i%20==0 or i==1:print(time.ctime(),i,{k:float(result[k][1].mean()) for k in pred})
    (dest/f'ready{rank}').touch()
    count=0
    for entry in tr.windows(records,dict(mean=0,std=1),6,True):
        batch.append(entry)
        count+=1
        if len(batch)==32:
            flush(count//32)
            batch.clear()
    if batch:flush(count//32+1)
    assert count==39806,count
    print('complete',count)

if __name__=='__main__' and sys.argv[1]!='check':
    run(int(sys.argv[1]))
