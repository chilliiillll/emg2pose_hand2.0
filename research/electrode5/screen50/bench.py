from tracking import *
import types,runpy,traceback
from torch.nn.utils.rnn import pad_sequence
from collections import defaultdict
ref=next(Path('../gru/eval').glob('*/b_electrode'))
src=ref/'adapter/scripts'
original=Path('../../disp200/event_eval/original').resolve()
sys.path.extend([str(original/'scripts'),str(src)])
from emg2pose_hand.constants import JOINT_NAMES
import emg2pose_hand.data
sys.path.insert(0,str(original/'results/r1_b_matched/p0_2026-12-15/source'))
sys.path.append(str(original))
from scripts.p0_common import FLEXION,grouped,SEED,read_record
import probes
from scipy.stats import rankdata
from argparse import Namespace

def write(p,d):
    p.write_text(json.dumps(d,default=lambda v:v.item(),indent=2))

def model(name):
    if name=='896':return model896()[0].decoder.cpu()
    dec=net().decoder
    if name!='C0':dec.load_state_dict(load(name+'.pt'))
    return dec.eval()

@torch.no_grad()
def long(m,cache,out):
    entries=json.loads((cache/'drives/manifest.json').read_text())['entries']
    work=[]
    for e in entries[:200]:
        with np.load(cache/'drives'/('%04d.npz'%e['id'])) as z:
            if not len(z['lengths']):continue
            for u,q in zip(*(np.split(z[k],np.cumsum(z['lengths'])[:-1]) for k in ['drive','truth'])):
                if len(q)>1:work.append((e['filename'],torch.tensor(u),torch.tensor(q)))
    work.sort(key=lambda r:len(r[1]))
    rows=defaultdict(lambda:defaultdict(list))
    m=m.cuda()
    for i in range(0,len(work),128):
        batch=work[i:i+128]
        x=pad_sequence([v[1] for v in batch],batch_first=True).cuda()
        pred=m(x,torch.stack([v[2][0] for v in batch]).cuda())['angles'].cpu()
        for (f,_,q),p in zip(batch,pred):
            p=p[:len(q)].rad2deg()
            q=q.rad2deg()
            err=(q-p).abs().mean(1)
            for a,b in [(50,100),(300,500),(500,1000),(1000,2000),(2000,None)]:
                if len(err)>a:rows[f][str(a)].extend(err[a:b].tolist())
            if len(q)<21:continue
            d=q[20:]-q[:-20]
            j=FLEXION[d[:,FLEXION].abs().argmax(1).numpy()]
            idx=torch.arange(len(j))
            v=d[idx,j]
            hold=d[:,FLEXION].abs().amax(1)<=2
            rows[f]['hold_mae'].extend(err[20:][hold].tolist())
            rows[f]['drift_deg_s'].extend(((p[20:]-p[:-20]).abs().mean(1)[hold]*5).tolist())
            for sign,key in [(-1,'ext'),(1,'flex')]:
                mask=v*sign>=10
                rows[f][key+'_recovery'].extend(((p[20:]-p[:-20])[idx,j][mask]/v[mask]).tolist())
                rows[f][key+'_mae'].extend((p[20:]-q[20:])[idx,j][mask].abs().tolist())
    m.cpu()
    per={f:{k:float(np.mean(v)) for k,v in rec.items() if v} for f,rec in rows.items()}
    summary={k:float(np.mean([r[k] for r in per.values() if k in r])) for k in set().union(*per.values())}
    write(out/'long.json',dict(summary=summary,recordings=per))
    print('long',summary)

def evaluate(name):
    print(time.ctime(),name)
    out=Path('eval')/name
    out.mkdir(parents=True,exist_ok=True)
    cache=out/'p0' if name=='896' else ref/'p0'
    dec=model(name).eval()
    if not (out/'long.json').exists() and 'step' not in name:long(dec,cache,out)
    runs=list(probes.observed(cache))
    z=dict(np.load(ref/'drive_ablation/gru_mix.npz'))
    states=probes.snapshots(dec,runs,'cpu')
    print('anchors',len(states))
    dst=out/'control2'
    dst.mkdir(exist_ok=True)
    def state(k,ids):
        return [torch.stack(v) for v in zip(*(states[tuple(a)] for a in ids))]
    def drive(key):
        return torch.tensor(np.stack([runs[i][1][t:t+51] for i,t in z[key]]))
    u,don=drive('anchors'),drive('source')
    for key,which in [('anchors','truth'),('source','donor')]:
        q=np.stack([runs[i][2][t:t+51:10][[0,1,2,5]] for i,t in z[key]])
        np.testing.assert_allclose(np.rad2deg(q),z[which],atol=1e-4)
    adapter=types.ModuleType('drive_states')
    adapter.root=out
    adapter.out=out
    adapter.probes=probes
    adapter.model=lambda k:dec
    sys.modules['drive_states']=adapter
    sys.modules.pop('u_control',None)
    import u_control as uc
    uc.inputs=lambda:(z,runs,u,don)
    uc.states=state
    s=state('gru',z['anchors'])
    results={}
    for n in [5,11]:
        alpha=torch.linspace(0,1,n)[None,:,None,None]
        pred=uc.many(dec,torch.lerp(u[:,None],don[:,None],alpha),s)[:,:,[10,20,50]].numpy()
        target=-pred[np.arange(len(u)),:,:,z['joint']]
        y=target-target[:,:1]
        np.savez(out/f'curve{n}.npz',response=y,rec=z['rec'],pred=pred)
        for h,t in enumerate([100,200,500]):
            a=y[:,:,h]
            d=np.diff(a,axis=1)
            results[f'{n}_{t}']=dict(strict=(d>0).all(1).mean(),reverse=(d<0).mean(),hit=(a[:,-1]>0).mean(),full=a[:,-1].mean(),slope=np.polyfit(np.linspace(0,1,n),a.T,1)[0].mean())
    write(out/'u7.json',results)
    print(name,'U7',results['5_100'])
    uc.scan('gru',z,runs,u,don)
    runpy.run_path(str(src/'u_transfer.py'))
    # The archived summary script reads its output directory relative to __file__.
    local=out/'adapter/scripts'
    local.mkdir(parents=True,exist_ok=True)
    import shutil
    shutil.copyfile(src/'u_results.py',local/'u_results.py')
    (out/'drive_ablation').mkdir(exist_ok=True)
    shutil.copyfile(ref/'drive_ablation/gru_mix.npz',out/'drive_ablation/gru_mix.npz')
    runpy.run_path(str(local/'u_results.py'))
    print('U12 complete')
    if 'step' not in name:
        matches=defaultdict(list)
        for r in json.loads((ref/'swap.json').read_text())['rows']:
            if r['condition']=='self':
                matches[r['task']].append(((r['run'],r['frame']),(r['donor_run'],r['donor_frame']),r['joint']))
        paired=original/'scripts/paired_probes.py'
        import ast
        tree=ast.parse(paired.read_text())
        tree.body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('state_batch','swap')]
        scope=globals().copy()
        exec(compile(tree,str(paired),'exec'),scope)
        aligned=[(f,u,q,b.copy()) for f,u,q,b in runs]
        for (i,t),values in states.items():aligned[i][3][t]=values[0].numpy()
        write(out/'swap.json',scope['swap'](dec,aligned,states,matches,'cpu'))
    (out/'done').touch()
    print(name,'done',time.ctime())

if __name__=='__main__':
    queue=['896','C0']+[f'C{i}-{suffix}' for suffix in ['step500','step2000','epoch20','epoch30','epoch50','best'] for i in [1,2,3]]
    while queue:
        for name in queue.copy():
            if (Path('eval')/name/'done').exists():
                queue.remove(name)
                continue
            if name not in ('896','C0') and not Path(name+'.pt').exists():continue
            if name.endswith('best') and not Path(name[:2]+'-epoch50.pt').exists():continue
            evaluate(name)
            queue.remove(name)
        if queue:time.sleep(20)
