import os,sys,time,torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from emg2pose_hand.models import CNNHand

rank = int(os.environ["RANK"])
torch.cuda.set_device(rank)
dev = torch.device(f"cuda:{rank}")
torch.use_deterministic_algorithms(True)
torch.manual_seed(42)
dist.init_process_group("nccl", rank=rank, world_size=3)
size,chunk = map(int,sys.argv[1:3])
encoder = sys.argv[3]
model = DistributedDataParallel(CNNHand(history_samples=400,output_stride=20,num_joints=20,dropout=0.2,
    encoder_type=encoder,encoder_kwargs=dict(token_samples=20,d_model=128,num_layers=2,num_heads=4),
    num_drives=40,gru_groups=1,activation_memory=False,encoder_chunk_size=chunk,dt=0.01,
    decoder_type="gru",decoder_kwargs={"hidden_size":128}).to(dev),device_ids=[rank])
opt = torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001)
emg = torch.randn(size,16,1380,device=dev)
angles = torch.randn(size,50,20,device=dev)
q0 = angles[:,0].contiguous()
v0 = torch.zeros_like(q0)
for step in range(2):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0=time.monotonic()
    opt.zero_grad()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        pred = model(emg,q0,v0)["angles"]
        loss = .6*torch.nn.functional.mse_loss(pred[:,1:],angles[:,1:]) + .2*torch.nn.functional.mse_loss((pred[:,1:]-pred[:,:-1])/.01,(angles[:,1:]-angles[:,:-1])/.01)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
    opt.step()
    torch.cuda.synchronize()
    print(f"rank={rank} {encoder} batch={size} chunk={chunk} step={step+1} loss={loss.item():.5f} elapsed={time.monotonic()-t0:.3f}s peak_alloc={torch.cuda.max_memory_allocated()/2**30:.3f}GiB peak_reserved={torch.cuda.max_memory_reserved()/2**30:.3f}GiB",flush=True)
dist.destroy_process_group()
