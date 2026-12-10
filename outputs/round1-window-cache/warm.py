from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import time
root=Path(__file__).resolve().parent
while not (root/'test/index.json').is_file():
    time.sleep(2)
started=time.perf_counter()
for path in sorted((root/'test').glob('*.bin')):
    with path.open('rb') as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
def warm(path):
    buf=bytearray(8*1024*1024)
    with path.open('rb',buffering=0) as f:
        while f.readinto(buf):
            pass
files=sorted((root/'train').glob('*.bin'))
with ThreadPoolExecutor(max_workers=4) as pool:
    for i,_ in enumerate(pool.map(warm, files),start=1):
        if i%20==0: print(i,'of',len(files),flush=True)
res=subprocess.check_output(['fincore','--bytes','--noheadings','--output','RES,SIZE',*files],text=True)
rows=[list(map(int,x.split())) for x in res.splitlines()]
resident=sum(x[0] for x in rows)/sum(x[1] for x in rows)
print(f'train cache residency {resident:.2%}; warm took {time.perf_counter()-started:.1f}s',flush=True)
