import fcntl,json,os,re,shlex,signal,statistics,subprocess,sys,time
from pathlib import Path
job=Path(__file__).resolve().parent
root=job.parents[2]
os.chdir(root)
old=job.with_name('bc_tune_workers6')
run=job.with_name('bc_gru1_lr3e-4')
core=shlex.split((old/'command.txt').read_text())
def mark(stage,**kw):
    p=job/'status.tmp'
    p.write_text(json.dumps(dict(stage=stage,**kw),indent=2))
    p.replace(job/'status.json')
def build(n, dest, probe=False):
    values={'num_workers':'8','batch_size':str(n),'checkpoint':str(job/'epoch2_batch_boundary.ckpt'),
            'hydra.run.dir':str(job/dest),'output_dir':str(job/dest if probe else run)}
    cmd=[a if a.split('=',1)[0] not in values else a.split('=',1)[0]+'='+values[a.split('=',1)[0]] for a in core]
    if probe: cmd[1:2]=[str(job/'probe.py'),'--config-path',str(root/'config')]
    if probe: cmd+=['+trainer.max_steps=1150','trainer.num_sanity_val_steps=0']
    return cmd
env=dict(os.environ,PYTHONPATH=str(root),CUDA_VISIBLE_DEVICES='0,1,2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',NCCL_P2P_DISABLE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',HYDRA_FULL_ERROR='1',PYTHONUNBUFFERED='1')
def probe(n):
    dest=f'probe_b{n}'
    cmd=build(n,dest,True)
    log=job/f'{dest}.log'
    samples=[]
    with log.open('w') as f:
        p=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        end=time.monotonic()+420
        while p.poll() is None:
            if time.monotonic()>end:
                os.killpg(p.pid,signal.SIGKILL)
                p.wait()
                raise RuntimeError(f'{dest} timed out')
            if re.search(r'epoch=3 batch=',log.read_text()):
                lines=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True)
                samples.append(statistics.mean(map(int,lines.split())))
            time.sleep(3)
        if p.returncode != 0:
            os.killpg(p.pid,signal.SIGKILL) if any(s.split()[0]==str(p.pid) and not s.split()[1].startswith('Z') for s in subprocess.check_output(['ps','-eo','pgid=,stat='],text=True).splitlines()) else None
            raise RuntimeError(f'{dest} exited {p.returncode}')
    rates=[int(v) for v in re.findall(r'epoch=3 batch=\d+ step=\d+ windows/s=(\d+)',log.read_text())]
    if len(rates)<3 or not samples: raise RuntimeError(f'{dest} missing samples')
    return dict(batch_size=n,workers=8,windows_s=statistics.median(rates[1:]),gpu_pct=round(statistics.mean(samples),1),rates=rates,gpu_samples=samples)
try:
    mark('waiting_for_epoch2')
    until=time.monotonic()+1200
    while not (job/'ready').exists():
        if time.monotonic()>until: raise RuntimeError('epoch 2 gate timed out')
        time.sleep(1)
    assert (job/'ready').read_text().strip()=='1020'
    with (root/'outputs/b48_lr_sweep/run.lock').open() as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        scores=[]
        baseline=json.loads((job.with_name('bc_epoch2_gate')/'benchmark.json').read_text())[0]
        errors=[]
        for n in (1280,1152):
            mark('benchmarking',batch_size=n,workers=8,results=scores,errors=errors)
            try:
                scores.append(probe(n))
            except RuntimeError as e:
                errors.append(str(e))
                continue
            (job/'benchmark.json').write_text(json.dumps(scores,indent=2))
            if scores[-1]['windows_s']>=baseline['windows_s']*1.03 and scores[-1]['gpu_pct']>baseline['gpu_pct']:
                break
        options=[s for s in scores if s['windows_s']>=baseline['windows_s']*1.03 and s['gpu_pct']>baseline['gpu_pct']]
        if not options:
            mark('paused_no_verified_gain',results=scores,errors=errors)
            sys.exit(0)
        best=max(options,key=lambda s:s['windows_s'])
        cmd=build(best['batch_size'],'training_hydra')
        (job/'command.txt').write_text(shlex.join(cmd)+'\n')
        mark('training',selected=best,results=scores)
        with (job/'training.log').open('a') as out:
            subprocess.run(cmd,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
        mark('comparing_fixed_validation',selected=best,results=scores)
        subprocess.run([sys.executable,str(job.with_name('bc_launch_lr3e-4')/'compare.py'),str(job.with_name('b_gru1')/'checkpoints/best.ckpt'),str(run/'checkpoints/best.ckpt')],env=env,check=True)
        mark('complete',selected=best,results=scores)
except Exception as exc:
    mark('failed',error=repr(exc))
    raise
