import fcntl, json, os, subprocess, sys, time
from pathlib import Path

run = Path(__file__).resolve().parent
root = run.parents[2]
os.chdir(root)
train = run.with_name('bc_train_b1152')
results = run / 'post_eval_status.json'

def mark(stage, **fields):
    p = results.with_suffix('.tmp')
    p.write_text(json.dumps(dict(stage=stage, **fields), indent=2))
    p.replace(results)

def read(file):
    return json.loads(file.read_text())

def evaluate(folder, stage, env, check):
    for attempt in (1, 2):
        mark(stage, attempt=attempt, checkpoint=str(checkpoint), epochs=fit['epochs'])
        with (folder/'supervisor.log').open('a') as log:
            p = subprocess.run([sys.executable, '-u', str(folder/'run.py')], env=env,
                               stdout=log, stderr=subprocess.STDOUT)
        if p.returncode == 0:
            check()
            return
        if attempt == 1:
            time.sleep(10)
    raise RuntimeError(f'{stage} failed twice, exit code {p.returncode}')

def check_full():
    result = read(run/'test_results.json')
    assert result['split']=='test' and not result['subset']
    assert result['encoder_type']=='transformer_bc' and Path(result['checkpoint']).resolve()==checkpoint
    assert result['selected_sessions']==len({r['session'] for r in result['sessions']})==6167

def check_5s():
    result = read(run/'test_5s_table5/comparison.json')
    assert result['sessions']==6167 and Path(result['checkpoint']).resolve()==checkpoint
    assert result['windows']>0 and set(result['table'])=={'user','stage','user_stage'}

with (run/'post_eval.lock').open('a') as own:
    fcntl.flock(own, fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        mark('waiting_for_training', training_status=str(train/'status.json'))
        with (root/'outputs/b48_lr_sweep/run.lock').open() as gpu:
            fcntl.flock(gpu,fcntl.LOCK_EX)
            fit = read(run/'fit_result.json')
            checkpoint = (run/'checkpoints/best.ckpt').resolve()
            assert fit['epochs']>=3 and fit['steps']>1020
            assert Path(fit['best']).resolve()==checkpoint and checkpoint.is_file()
            lib = run.with_name('b_gru1')/'test_5s_table5'
            env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root),str(lib))),
                       CUDA_VISIBLE_DEVICES='0,1,2', OMP_NUM_THREADS='1',
                       OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')
            evaluate(run/'full_test_resume','full_test',env,check_full)
            evaluate(run/'test_5s_table5','test_5s',dict(env,CUDA_VISIBLE_DEVICES=''),check_5s)
            mark('complete',checkpoint=str(checkpoint),epochs=fit['epochs'],
                 full_test=str(run/'test_results.json'),test_5s=str(run/'test_5s_table5/comparison.json'))
    except Exception as exc:
        mark('failed',error=repr(exc))
        raise
