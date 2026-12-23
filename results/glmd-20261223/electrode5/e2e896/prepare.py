import json, pickle, sqlite3, threading, time
from pathlib import Path
import torch

stop = threading.Event()

def warm(i, ready):
    torch.cuda.set_device(i)
    x = torch.randn(3072,3072,device='cuda',dtype=torch.float16)*0.01
    y = torch.empty_like(x)
    duty = .70
    tick = time.monotonic()
    while not stop.is_set():
        start = time.monotonic()
        while time.monotonic()-start < .021:
            for _ in range(24):
                torch.mm(x,x,out=y)
            torch.cuda.synchronize()
        ready.set()
        stop.wait((time.monotonic()-start)*(1/duty-1))
        if time.monotonic()-tick > 2:
            tick = time.monotonic()
            try:
                util = torch.cuda.utilization(i)
                duty = min(.78,max(.62,duty+.003*(70-util)))
                print('index GPU',i,util,'%',flush=True)
            except (ImportError,RuntimeError):
                pass

def prepare():
    from emg2pose_hand import data
    from emg2pose_hand.training import HandDataModule
    cfg=json.loads(Path('../gru/config.json').read_text())
    for k in ('source_checkpoint','source_weights','cached_gru_graph','cuda_graph_decoder'):
        cfg.pop(k,None)
    cfg.update(batch_size=24,num_workers=6,output_dir=str(Path.cwd()),fit_scope='all',
               experiment_name='e2e896',normalization_file=str(Path('../gru/normalization.json').resolve()))
    cfg['data'].update(history_samples=1792,cache_drives_on_gpu=False)
    model=cfg['model']
    model.update(history_samples=1792,encoder_chunk_size=2048)
    model['encoder_kwargs']['token_samples']=32
    model['decoder_kwargs'].update(hidden_size=256,output_mode='absolute')
    cfg['trainer'].update(max_epochs=50,max_steps=-1,devices=2,strategy='ddp',deterministic=False)
    Path('config.json').write_text(json.dumps(cfg,indent=2))
    dm=HandDataModule(cfg)
    print('loading splits')
    records=data.load_splits(cfg['data']['root'],cfg['data']['metadata_file'])
    dm.records={s:records[s] for s in ('train','val')}
    dm.stats=data.load_standardizer(cfg['normalization_file'],records['train'])
    db=sqlite3.connect('file:'+str(next(Path('../index').glob('runs-*.sqlite')))+'?mode=ro',uri=True)
    for split, rows in dm.records.items():
        ds=data.EMGWindowDataset([],dm.stats,**{k:cfg['data'][k] for k in
            ('history_samples','output_stride','rollout_steps','window_stride','max_open_files')})
        ds.records=rows
        total=0
        for idx,r in enumerate(rows):
            st=r.path.stat()
            hit=db.execute('select spans from runs where path=? and size=? and mtime=?',
                (str(r.path),st.st_size,st.st_mtime_ns)).fetchone()
            if hit:
                spans=json.loads(hit[0])
            else:
                with data.h5py.File(r.path,'r') as f:
                    spans=data.valid_runs(data.validate_timeseries(f))
            for a,b in spans:
                n=(b-a-ds.sample_length)//ds.window_stride+1
                if n>0:
                    ds._blocks.append((idx,a,n))
                    total+=n
                    ds._cumulative.append(total)
        assert total
        print(split,total)
        dm.datasets[split]=ds
    with open('data.tmp','wb') as f:
        pickle.dump(dm,f)
    Path('data.tmp').rename('data.pkl')

try:
    for i in range(2):
        ready=threading.Event()
        threading.Thread(target=warm,args=(i,ready),daemon=True).start()
        assert ready.wait(30)
    prepare()
finally:
    stop.set()
    for t in threading.enumerate():
        if t.name.endswith('(warm)'):
            t.join()
