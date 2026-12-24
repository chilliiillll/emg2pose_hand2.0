from tracking import *
import pickle,sqlite3,hashlib
from emg2pose_hand.data import EMGWindowDataset
from torch.utils.data import DataLoader,Subset
folder=Path('glmd')
def build(rank):
    torch.cuda.set_device(rank)
    m,stats=model896()
    m.requires_grad_(False)
    with open('../e2e896/data.pkl','rb') as f:dm=pickle.load(f)
    db=sqlite3.connect('file:'+str(next(Path('../index').glob('runs-*.sqlite')))+'?mode=ro',uri=True)
    for split in ['val','train']:
        records=dm.records[split]
        ds=EMGWindowDataset([],dm.stats,history_samples=1792,rollout_steps=500,window_stride=10000)
        ds.records=records
        ds.sessions=records
        total=0
        for i,r in enumerate(records):
            spans=db.execute('select spans from runs where path=?',(str(r.path),)).fetchone()[0]
            for a,b in json.loads(spans):
                n=(b-a-ds.sample_length)//10000+1
                if n>0:
                    total+=n
                    ds._blocks.append((i,a,n))
                    ds._cumulative.append(total)
        print(split,total,flush=True)
        if split=='val':(folder/f'index{rank}').touch()
        starts=[i for i in range(rank*32,total,64) if not (folder/f'{split}{i:06}.pt').exists()]
        ids=[i for j in starts for i in range(j,min(j+32,total))]
        batches=DataLoader(Subset(ds,ids),batch_size=32,num_workers=10,pin_memory=True,prefetch_factor=2)
        with torch.inference_mode():
            for k,(j,b) in enumerate(zip(starts,batches)):
                t=time.perf_counter()
                u=m._encode_windows(b['emg'].cuda())
                assert u.shape[1:]==(500,40) and torch.isfinite(u).all()
                save(torch.cat([u.cpu(),b['joint_angles']],2),folder/f'{split}{j:06}.pt')
                if k%50==0:print(time.ctime(),rank,split,k,len(starts),flush=True)
                time.sleep(.23*(time.perf_counter()-t))
        ds.close()
        save(total,folder/f'{split}{rank}.count')
if __name__=='__main__':build(int(sys.argv[1]))
