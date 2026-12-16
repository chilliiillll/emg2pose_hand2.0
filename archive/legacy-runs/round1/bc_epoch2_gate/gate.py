from pathlib import Path
import os,signal,time,torch,shutil
root=Path(__file__).resolve().parent
prev=root.with_name('bc_tune_workers6')
p=root.with_name('bc_gru1_lr3e-4')/'checkpoints/last.ckpt'
pid=int((prev/'launcher.pid').read_text())
assert os.getsid(pid)==os.getpgid(pid)==pid
assert b'bc_tune_workers6/launch.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
stamp=None
while True:
    now=p.stat().st_mtime_ns
    if now!=stamp:
        try:
            c=torch.load(p,map_location='cpu',weights_only=False)
        except (OSError, RuntimeError, EOFError):
            time.sleep(.1)
            continue
        stamp=now
        step=c['global_step']
        print('checkpoint',step,flush=True)
        if step>=1020:
            os.killpg(pid,signal.SIGSTOP)
            shutil.copy2(p,root/'epoch2.ckpt')
            assert step==1020 and c['optimizer_states']
            os.killpg(pid,signal.SIGKILL)
            (root/'ready').write_text(str(step)+'\n')
            print('stopped at checkpoint',step,flush=True)
            break
    time.sleep(.12)
