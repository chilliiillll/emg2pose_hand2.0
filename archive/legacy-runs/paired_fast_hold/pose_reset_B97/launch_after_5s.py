"""Wait using only the standard library until the full B97 5-s report is committed."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

out = Path(__file__).resolve().parent
root = out.parents[2]
five = root/'outputs/round1/b_gru1/test_5s_table5'
def status(stage, **fields):
    tmp = out/'status.tmp'
    tmp.write_text(json.dumps(dict(stage=stage, **fields), indent=2))
    tmp.replace(out/'status.json')

with (out/'queue.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out/'done.json').exists():
        sys.exit(0)
    status('waiting_for_full_5s_test')
    try:
        while True:
            result = five/'comparison.json'
            progress = json.loads((five/'progress.json').read_text())
            if result.is_file() and progress.get('finished') and progress['done']==progress['selected']==6167:
                report=json.loads(result.read_text())
                assert report['sessions']==6167 and set(report['table'])=={'user','stage','user_stage'}
                expected=json.loads((out.parent/'checkpoints.json').read_text())['final_B']['sha256']
                assert report['sha256']==expected
                break
            time.sleep(20)
        status('running_cpu',pid=os.getpid())
        subprocess.run([sys.executable,str(out/'experiment.py')],cwd=root,check=True)
        status('complete',metrics='events_metrics.csv')
    except Exception as err:
        status('failed',error=repr(err))
        raise
