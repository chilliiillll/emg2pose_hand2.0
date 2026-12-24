import pickle
import os
import time
from pathlib import Path
import numpy as np
import torch
import pytorch_lightning as pl
from emg2pose_hand.training import HandModule

class LocalWindows:
    def __init__(self, dataset, split):
        self.dataset = dataset
        self.root = Path("local_windows") / split
        self.root.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.dataset)

    def close(self):
        self.dataset.close()

    def __getitem__(self, index):
        path = self.root / f"{index}.bin"
        if path.exists():
            arr = np.fromfile(path, dtype=np.float32)
            angles = torch.from_numpy(arr[188352:198352].reshape(500, 20))
            return dict(emg=torch.from_numpy(arr[:188352].reshape(16, 11772)),
                        joint_angles=angles, dt=torch.from_numpy(arr[198352:]),
                        q0=angles[0], v0=torch.zeros(20))
        item = self.dataset[index]
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("wb") as f:
            for key in ("emg", "joint_angles", "dt"):
                item[key].numpy().tofile(f)
        tmp.replace(path)
        return {k:item[k] for k in ("emg","joint_angles","dt","q0","v0")}

class Report(pl.Callback):
    def on_after_backward(self,trainer,module):
        if trainer.global_step==0:
            for name,part in [('encoder',module.model.encoder),('decoder',module.model.decoder)]:
                norm=torch.stack([p.grad.norm() for p in part.parameters()]).norm()
                assert torch.isfinite(norm) and norm>0
                print(trainer.global_rank,name,'gradient',norm.item())

    def on_train_batch_end(self,trainer,module,outputs,batch,batch_idx):
        if trainer.is_global_zero and (batch_idx in (0,1,9) or batch_idx%25==24):
            print(time.strftime('%F %T'),'epoch',trainer.current_epoch+1,'step',trainer.global_step,'loss',outputs['loss'].item(),
                  'peak GB',torch.cuda.max_memory_allocated()/1e9)
        if trainer.global_step == 10 or trainer.global_step % 100 == 0:
            trainer.save_checkpoint('rolling.tmp')
            if trainer.is_global_zero:
                os.replace('rolling.tmp', 'rolling.ckpt')

    def on_validation_epoch_end(self,trainer,module):
        if trainer.is_global_zero:
            print('validation',trainer.current_epoch+1,trainer.callback_metrics)

seed=int(os.getenv("P11_SEED","42"))
pl.seed_everything(seed,workers=True)
with open('data.pkl','rb') as f:
    dm=pickle.load(f)
cfg=dm.config
import json
cfg['model']['encoder_chunk_size']=4096
cfg['num_workers']=16
if "P11_SEED" in os.environ:
    cfg.update(seed=seed,output_dir=str(Path.cwd()),num_workers=5)
cfg['share_patches']=True
for split, dataset in dm.datasets.items():
    dm.datasets[split]=LocalWindows(dataset,split)
if int(__import__('os').environ.get('LOCAL_RANK',0))==0:
    with open('config.json','w') as out:
        json.dump(cfg,out,indent=2)
module=HandModule(cfg,dm.stats)
module.model.share_patches=True
ckpt=pl.callbacks.ModelCheckpoint(dirpath='checkpoints',monitor='val/mae_deg',mode='min',
    save_last=True,save_top_k=1,filename='best-{epoch:02d}')
trainer=pl.Trainer(**cfg['trainer'],logger=pl.loggers.CSVLogger('.',name='metrics',version=1),
                   callbacks=[ckpt,Report()])
resume=max((p for p in (Path('rolling.ckpt'),Path('checkpoints/last.ckpt')) if p.exists()),
           key=lambda p:p.stat().st_mtime,default=None)
trainer.fit(module,datamodule=dm,ckpt_path=resume)
print('best',ckpt.best_model_path,ckpt.best_model_score)
