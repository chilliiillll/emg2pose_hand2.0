import os, sys, subprocess, shutil, hashlib
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
out=Path(__file__).resolve().parent
src=out.parent/'experiments/cpu5s/electrode5/screen50'
os.chdir(out)
jobs=[]
for folder in ['P6','P7','P8','P10','P11','P6B','Plus']:
    (out/folder).mkdir(exist_ok=True)
    for f in (src/folder).rglob('*.csv'):
        if 'upstream' in f.parts or f.stat().st_size>500000000: continue
        dest=out/f.relative_to(src)
        dest.parent.mkdir(exist_ok=True,parents=True)
        if not dest.exists(): shutil.copyfile(f,dest)
for f in (src/'P6').glob('r[01]_*.pt'):
    dest=out/'P6'/f.name
    if not dest.exists(): dest.symlink_to(f)
for tag in ['p10','p7','p8','p11','p6']:
    jobs.append([tag+'_stats.py'])
for f in Path('Plus').glob('*/scores.csv'): jobs.append(['plus_stats.py',f.parent.name])
for f in Path('Plus').glob('*/QR/Q.csv'): jobs.append(['qr_stats.py',str(f.parent.parent)])
for job in jobs:
    name='_'.join(job).replace('/','_')
    with open(name+'.log','w') as log:
        ret=subprocess.run([sys.executable,src/job[0],*job[1:]],stdout=log,stderr=log)
    print(job,ret.returncode,flush=True)
