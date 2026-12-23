from base import *
import numpy as np
import sqlite3,pickle
from scipy.spatial import cKDTree

def make():
    with open('../e2e896/data.pkl','rb') as f:
        records=pickle.load(f).records['train']
    db=sqlite3.connect('file:'+str(next(Path('../index').glob('runs-*.sqlite')))+'?mode=ro',uri=True)
    rec=[]
    for i,r in enumerate(records):
        spans=json.loads(db.execute('select spans from runs where path=?',(str(r.path),)).fetchone()[0])
        rec.extend([i]*sum(max(0,1+(b-a-10380)//10000) for a,b in spans))
    assert len(rec)==92417
    files=np.array(rec)
    fe=np.array([0,2,3,5,6,7,9,10,11,13,14,15,17,18,19])
    poses,holds,delta=[],[],[]
    for p in sorted(Path('train').glob('*.pt')):
        if not p.stem.isdigit(): continue
        _,y=load(p)
        q=np.rad2deg(y[:,60:111].numpy())
        poses.append(q[:,0])
        d=q[:,10,fe]-q[:,0,fe]
        holds.append((np.ptp(q[:,:,fe],axis=1).max(1)<=5)&(abs(d).max(1)<=2))
        delta.append(d)
    q,d=np.concatenate(poses),np.concatenate(delta)
    assert len(q)==len(files)
    h=np.flatnonzero(np.concatenate(holds))
    j=abs(d).argmax(1)
    peak=d[np.arange(len(d)),j]
    pairs=[]
    for sign in [-1,1]:
        src=np.flatnonzero(sign*peak>=10)
        tree=cKDTree(q[src])
        for chunk in np.array_split(h,32):
            dist,k=tree.query(q[chunk],k=min(64,len(src)))
            donor=src[k]
            target=fe[j[donor]]
            valid=(files[chunk,None]!=files[donor])&(dist<=15*np.sqrt(20))&(abs(q[chunk[:,None],target]-q[donor,target])<=10)
            r=np.where(valid.any(1))[0]
            c=valid.argmax(1)[r]
            pairs.extend(zip(chunk[r],donor[r,c],target[r,c],np.full(len(r),sign)))
    print('train-only pairs',len(pairs),flush=True)
    assert len(pairs)>1000
    save(torch.tensor(np.array(pairs),dtype=torch.long),'pairs.pt')
if __name__=='__main__':
    make()
