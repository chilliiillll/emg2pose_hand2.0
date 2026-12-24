from base import *
import sys,csv,numpy as np
sys.path.append('../../disp200')
import evaluate_tracking as tr
from emg2pose_hand.data import SessionRecord
def model896(device="cuda"):
    ck=torch.load(next(Path('../e2e896/checkpoints').glob('best*.ckpt')),map_location='cpu',weights_only=False)
    model=CNNHand(**ck['hyper_parameters']['config']['model'])
    model.load_state_dict({k.removeprefix('model.'):v for k,v in ck['state_dict'].items()})
    model.share_patches=True
    return model.to(device).eval(),ck['normalization']

def items(split):
    result=[]
    with open(cfg['data']['metadata_file'],encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['split']!=split:continue
            name=r['filename'].strip()
            path=Path(cfg['data']['root'])/name
            if not path.suffix:path=path.with_suffix('.hdf5')
            result.append((SessionRecord(path,split,r['generalization'],name),r['user']))
    return sorted(result,key=lambda z:str(z[0].path))

@torch.inference_mode()
def run(rank):
    model,stats=model896()
    tr.LEFT=1790
    rows=[]
    batch=[]
    def flush():
        rows.extend(tr.score_batch(model,batch,'cuda',True))
        batch.clear()
        if len(rows)%512==0 or len(rows)==32:print(time.ctime(),len(rows))
    for info,x,y in tr.windows(items('test')[rank::2],stats,2,True):
        info['q0']=y[0].tolist()
        batch.append((info,np.pad(x,((1,0),(0,0)),mode='edge'),y))
        if len(batch)==32:flush()
    if batch:flush()
    tmp=Path(f'track{rank}.tmp')
    tmp.write_text(json.dumps(rows))
    tmp.rename(f'track{rank}.json')
    print('shard complete',len(rows))
    if all(Path(f'track{k}.json').exists() for k in range(2)):
        rows=sum([json.loads(Path(f'track{k}.json').read_text()) for k in range(2)],[])
        assert len(rows)==len(set((r['filename'],r['target_start']) for r in rows))==39806,len(rows)
        summary=tr.summarize(rows,True)
        print({k:v['mae_deg'] for k,v in summary.items()})
        Path('tracking896.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':run(int(sys.argv[1]))
