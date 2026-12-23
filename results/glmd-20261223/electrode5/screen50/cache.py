from base import *
import pickle,sqlite3,threading,sys
import numpy as np
import bisect
from emg2pose_hand.window_cache import window_dtype
from torch.utils.data import DataLoader,Subset
from emg2pose_hand.data import EMGWindowDataset

rank=int(sys.argv[1])-2
stop=threading.Event()
ready=threading.Event()

class Joined:
    def __init__(self,ds,split):
        self.ds=ds
        self.root=Path('../../../round1-window-cache')/split
        self.dtype=window_dtype(json.loads((self.root/'index.json').read_text())['options'])
        self.maps={}

    def __getitem__(self,i):
        ds=self.ds
        b=bisect.bisect_right(ds._cumulative,i)
        sid,start,_=ds._blocks[b]
        start+=(i-(ds._cumulative[b-1] if b else 0))*10000
        shard=sid//128*128
        if shard not in self.maps:
            self.maps[shard]=np.memmap(self.root/f'{shard:05}.bin',dtype=self.dtype,mode='r')
        rows=self.maps[shard]
        l=int(rows['session'].searchsorted(sid))
        r=int(rows['session'].searchsorted(sid,side='right'))
        pos=l+int(rows['start'][l:r].searchsorted(start))
        block=rows[pos:pos+10]
        if pos+10>r or not np.array_equal(block['start'],start+1000*np.arange(10)):
            src=ds[i]
            return {k:src[k] for k in ['emg','joint_angles']}
        x=np.concatenate([block[0]['emg'],block['emg'][1:,:,380:].transpose(1,0,2).reshape(16,-1)],1)
        return dict(emg=torch.from_numpy(x),joint_angles=torch.from_numpy(block['angles'].copy().reshape(500,20)))

def warm():
    x=torch.randn(3072,3072,device='cuda',dtype=torch.float16)*.01
    y=torch.empty_like(x)
    while not stop.is_set():
        t=time.perf_counter()
        for _ in range(64):
            torch.mm(x,x,out=y)
        pace(t)
        ready.set()

def index():
    with open('../e2e896/data.pkl','rb') as f:
        dm=pickle.load(f)
    db=sqlite3.connect('file:'+str(next(Path('../index').glob('runs-*.sqlite')))+'?mode=ro',uri=True)
    for split,records in dm.records.items():
        ds=EMGWindowDataset([],dm.stats,history_samples=400,rollout_steps=500,window_stride=10000)
        ds.records=records
        total=0
        for i,r in enumerate(records):
            row=db.execute('select spans from runs where path=?',(str(r.path),)).fetchone()
            for a,b in json.loads(row[0]):
                n=(b-a-ds.sample_length)//10000+1
                if n>0:
                    total+=n
                    ds._blocks.append((i,a,n))
                    ds._cumulative.append(total)
        assert total==dict(train=92417,val=9510)[split],total
        print('indexed',split,total)
        yield split,ds

@torch.no_grad()
def main():
    thread=threading.Thread(target=warm,daemon=True)
    thread.start()
    try:
        assert ready.wait(45)
        data=list(index())
    finally:
        stop.set()
        thread.join()
    m=net().cuda()
    # All 20-sample electrode patches are aligned on the output hop.
    for split,ds in reversed(data):
        folder=Path(split)
        folder.mkdir(exist_ok=True)
        starts=[i for i in range(rank*64,len(ds),128) if not (folder/f'{i:06}.pt').exists()]
        ids=[j for i in starts for j in range(i,min(i+64,len(ds)))]
        joined=Joined(ds,split)
        for j in [rank,len(ds)//2+rank,len(ds)-1-rank]:
            raw=ds[j]
            for key,v in joined[j].items():
                torch.testing.assert_close(v,raw[key],atol=0,rtol=0)
        ds.close()
        print('verified',split)
        batches=DataLoader(Subset(joined,ids),batch_size=64,num_workers=2,pin_memory=True,prefetch_factor=3)
        for k,(i,b) in enumerate(zip(starts,batches)):
            t=time.perf_counter()
            x=b['emg'].cuda()
            enc=m.encoder
            p=x.unfold(-1,20,20).transpose(1,2)
            tokens=enc.patch_projection(p)
            blocks=tokens.unfold(1,20,1).transpose(-1,-2).flatten(0,1)
            out=torch.cat([enc.shared_head(enc.temporal(w)[:,-1]).sigmoid() for w in blocks.split(4096)])
            u=out.view(len(x),500,40)
            if k==0:
                torch.testing.assert_close(u[:1],m._encode_windows(x[:1]),atol=2e-5,rtol=2e-5)
            pace(t)
            save((u.cpu(),b['joint_angles'].clone()),folder/f'{i:06}.pt')
            if k%25==0:
                print(time.ctime(),split,k+1,len(starts))
    Path(f'ready{rank}').touch()
main()
