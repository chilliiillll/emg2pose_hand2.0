"""Check a complete BF16 training step against eager execution."""
import sys
import time
from pathlib import Path
import torch
from emg2pose_hand.training import HandModule

path = Path(sys.argv[1])
module = HandModule.load_from_checkpoint(str(path), map_location="cpu").cuda().train()
module.log = lambda *args, **kwargs: None
batch = dict(emg=torch.randn(192,16,1380,device="cuda"),
             q0=torch.randn(192,20,device="cuda"), v0=torch.zeros(192,20,device="cuda"),
             joint_angles=torch.randn(192,50,20,device="cuda"),
             dt=torch.full((192,49),.01,device="cuda"))
initial = {k:v.clone() for k,v in module.state_dict().items()}


def run(enabled):
    module.load_state_dict(initial)
    module.config["gru_graph"] = True
    module.config["full_graph"] = enabled
    if hasattr(module, "_trajectory_graph"):
        del module._trajectory_graph
    optimizer = module.configure_optimizers()
    torch.manual_seed(1234)
    results = []
    for i in range(3):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(18):
            batch["emg"].normal_()
            batch["q0"].normal_()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = module.training_step(batch, 0)
            (loss/18).backward()
            results.append(loss.detach())
        optimizer.step()
        torch.cuda.synchronize()
        print(enabled, i, (time.perf_counter()-start)/18)
        results.extend(p.grad.clone() for p in module.parameters() if p.grad is not None)
    return results + [p.detach().clone() for p in module.parameters()]


ref = run(False)
fast = run(True)
assert len(ref) == len(fast)
for a,b in zip(ref, fast):
    torch.testing.assert_close(a,b,rtol=0,atol=0)
print("exact match", len(ref))
