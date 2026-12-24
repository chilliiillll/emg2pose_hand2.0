from bench import *
from scripts.p0_probes import motion_probe
from scripts.p0_common import write_json

def probe():
    dst=Path('eval/896')
    if (dst/'p01.json').exists():return
    result=motion_probe(Namespace(output=dst/'p0',device='cuda'))
    print('probe',result['scored_frames'])
    assert result['scored_frames']==641536
    write_json(dst/'p01.json',result)

@torch.inference_mode()
def run():
    for i in [1,2,3]:
        while not Path(f'C{i}-epoch50.pt').exists():time.sleep(60)
    time.sleep(10)
    refrows=sum([json.loads(Path(f'track{i}.json').read_text()) for i in range(2)],[])
    index={(r['filename'],r['target_start']):r['q0'] for r in refrows}
    assert len(index)==39806
    models=[net().cuda().eval() for _ in range(4)]
    for i in range(1,4):models[i].decoder.load_state_dict(load(f'C{i}-best.pt'))
    stats=json.loads(Path('../gru/normalization.json').read_text())
    batch=[]
    scores=[[] for _ in models]
    def flush():
        for m,rows in zip(models,scores):rows.extend(tr.score_batch(m,batch,'cuda',True))
        batch.clear()
        if len(scores[0])%1024==0:print(time.ctime(),len(scores[0]))
    for info,x,y in tr.windows(items('test'),stats,1,True):
        np.testing.assert_array_equal(index.pop((info['filename'],info['target_start'])),y[0])
        batch.append((info,x,y))
        if len(batch)==32:flush()
    if batch:flush()
    assert not index
    for i,rows in enumerate(scores):
        summary=tr.summarize(rows,True)
        write(Path(f'trackingC{i}.json'),summary)
        print(i,{k:v['mae_deg'] for k,v in summary.items()})
if __name__=='__main__':
    try:probe()
    except Exception:traceback.print_exc()
    run()
