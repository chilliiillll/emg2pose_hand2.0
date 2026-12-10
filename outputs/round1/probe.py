import json, sys, time
from pathlib import Path
import torch
from emg2pose_hand.training import HandModule
model_name, device_num = sys.argv[1:3]
device=torch.device("cuda",int(device_num))
torch.cuda.set_device(device)
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True,warn_only=True)
cfg=json.loads(Path('outputs/transformer-b-4090x3-ddp/config.json').read_text())
cfg['model'].update(encoder_type=model_name,gru_groups=1,num_drives=40,activation_memory=False)
for b in (256,1024):
    module=HandModule(cfg).to(device).train()
    optimizer=module.configure_optimizers()
    batch=dict(emg=torch.randn(b,16,1380,device=device),q0=torch.zeros(b,20,device=device),v0=torch.zeros(b,20,device=device),joint_angles=torch.randn(b,50,20,device=device),dt=torch.full((b,49),.01,device=device))
    for chunk in (1024,4096):
        module.model.encoder_chunk_size=chunk
        torch.cuda.reset_peak_memory_stats(device)
        for i in range(4):
            torch.cuda.synchronize(device)
            if i==1: start=time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16): loss=module.training_step(batch,0)
            loss.backward()
            optimizer.step()
        torch.cuda.synchronize(device)
        print(model_name,b,chunk,'windows/s',round(3*b/(time.monotonic()-start)), 'peak_GiB', round(torch.cuda.max_memory_reserved(device)/2**30,2),flush=True)
    del optimizer,module,batch,loss
    torch.cuda.empty_cache()
