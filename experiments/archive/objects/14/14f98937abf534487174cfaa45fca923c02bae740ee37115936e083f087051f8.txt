from tracking import *
from emg2pose_hand.evaluation import predict_session
from collections import Counter
import ast
source=Path('../../disp200/event_eval/publish/scripts/frontend_tracking.py')
tree=ast.parse(source.read_text())
tree.body=[v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=='score']
from emg2pose_hand.constants import JOINT_NAMES
FE=np.flatnonzero([s.endswith('_FE') for s in JOINT_NAMES])
exec(compile(tree,str(source),'exec'))
ref=next(Path('../gru/eval').glob('*/b_electrode'))
records=items('val')[:200]
for i,(rec,_) in enumerate(records):
    assert rec.filename==json.loads((ref/'matched200'/f'{i:03}.json').read_text())['session']
def run(name):
    if name=='896':
        m,stats=model896()
    else:
        m=net()
        if name!='C0':m.decoder.load_state_dict(load(name+'.pt'))
        m.cuda()
        stats=json.loads(Path('../gru/normalization.json').read_text())
    folder=Path('eval')/name/'matched200'
    folder.mkdir(parents=True,exist_ok=True)
    sums=Counter()
    for i,(r,_) in enumerate(records):
        f=folder/f'{i:03}.json'
        if not f.exists():
            roll=predict_session(m,r.path,stats,device='cuda',chunk_steps=1024)
            totals=score(roll) if roll is not None else {}
            f.write_text(json.dumps(dict(session=r.filename,totals=totals)))
        sums.update(json.loads(f.read_text())['totals'])
        if i%20==0:print(name,i,time.ctime())
    denom={k:'n_'+k for k in ['0.5-1s','3-5s','5-10s','10-20s']}
    denom.update(hold_mae='hold',hold_drift_deg_s='hold',fast_endpoint_mae='fast',other19_mae='fast',shortfall_deg='fast',miss_rate='fast',delay_ms='detected')
    res={k:sums[k]/sums[n] for k,n in denom.items()}
    print(name,res)
    (folder.parent/'p03.json').write_text(json.dumps(dict(summaries=res,counts={n:sums[n] for n in set(denom.values())}),indent=2))
for name in ['896','C0']+[f'C{k}-{t}' for t in ['epoch20','epoch50','best'] for k in [1,2,3]]:
    if (Path('eval')/name/'p03.json').exists():continue
    if name not in ('896','C0'):
        while not Path(name+'.pt').exists():time.sleep(20)
    run(name)
