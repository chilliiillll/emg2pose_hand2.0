from p11_cd import *
from tracking import model896, items
from gltrain import GLMD
from emg2pose_hand.data import validate_timeseries
import h5py
from concurrent.futures import ThreadPoolExecutor

folder=P/'I4-reset'/'checks'
folder.mkdir(exist_ok=True)

def frozen_inputs():
    labels=pd.read_csv('Plus/pilot/QR/candidates.csv')
    assert len(labels)==143 and not (labels.P6|labels.P7).any()
    paths={r.filename:r.path for r,_ in items('test')}
    def read(row):
        start=row.target_start-1790
        with h5py.File(paths[row.filename]) as f:
            chunk=validate_timeseries(f)[start:start+7991]
        return chunk['emg'].astype('float32'),chunk['joint_angles'][1790].astype('float32')
    with ThreadPoolExecutor(8) as pool:
        x,q=zip(*pool.map(read,labels.itertuples()))
    return labels,t.tensor(np.stack(x)),t.tensor(np.stack(q)).cuda()

def run(seed, arm, active, inputs=None):
    b1=arm.startswith('B1')
    root=P/'H'/str(seed)/('B1' if b1 else 'FT1')
    m=(GRU512() if b1 else Decoder()).cuda().eval()
    m.load_state_dict(load(root/'decoder.pt'))
    C=load(root/'C.pt').cuda()
    if inputs is None:
        u,q=[v.cuda() for v in load(root/'test.pt')]
        labels=pd.read_csv('P7/test.csv')
    else:
        labels,u,q=inputs
    ix=t.arange(len(q),device='cuda').repeat_interleave(8)
    target=amp[:8].repeat(len(q))
    h=q.new_zeros(len(q),C.size(1))
    def tick(x,q,h,global_fb):
        if b1:
            h=m.cell(t.cat([x,global_fb],1),h)
            return m.head(h),h
        g=m.global_cell(t.cat([x,global_fb],1),h[:,:256])
        m.mode='global_fixed'
        return m.tick(x,q,t.cat([g,h[:,256:]],1))
    for x in u[:,:60].unbind(1):
        q,h=tick(x,q,h,q)
    nq=q=q[ix]
    nh=h=h[ix]
    ctrl=target*0
    proj=target*0
    reset=target*0
    clamp=target*0
    ys=[]
    if b1:
        w=m.head.weight
        bases=[t.linalg.qr(t.cat([w[:k],w[12:]]).T.double()).Q.float() for k in [4,8]]
    for j in range(60):
        x=u[ix,60+j]
        fb=q.clone()
        if 'gamma1' not in arm: fb[:,4:12]=nq[:,4:12]
        local=q
        if arm=='A01-clamp' and 39<=j<=59:
            local=q.clone()
            clamp=t.maximum(clamp,(q-nq)[:,4:8].abs().amax(1).rad2deg())
            local[:,4:8]=nq[:,4:8]
        nq,nh=tick(x,nq,nh,nq)
        raw,h=tick(x,local,h,fb)
        v=target.deg2rad()*smooth((j+1)/10)
        e=t.zeros_like(raw)
        if j<40:
            e[:,4:8]=(nq-raw)[:,4:8]
            e[:,5]+=v*(1 if j<10 else 1-smooth((j-9)/30))
        if j<10 or (active and (arm!='B1-pulse' or j<=40)):
            e[:,8:12]=(nq-raw)[:,8:12]
            e[:,9]+=v
        z=e@C
        edited=(h+z/(z.norm(dim=1,keepdim=True)/3).clamp_min(1)).clamp(-1,1)
        effort=(edited-h).norm(dim=1)
        if j>=39: ctrl+=effort
        if j==40: pulse=effort
        h=edited
        if b1:
            basis=bases[int('16' in arm and j>=40)]
            corr=((h-nh)@basis)@basis.T
            if j>=39: proj+=corr.norm(dim=1)
            h=h-corr
        q=output(m,h)
        if j==39:
            gap=(q-nq)[:,4:8].abs().amax(1).rad2deg()
            if b1 and 'base' not in arm:
                reset=(h-nh).norm(dim=1)
                h=nh.clone()
                q[:,4:8]=nq[:,4:8]
            if 'local-reset' in arm:
                reset=(h-nh)[:,362:468].norm(dim=1)
                h[:,362:468]=nh[:,362:468]
                q=output(m,h)
        ys.append((q-nq).rad2deg())
        if j==39 and arm=='A01-once': q[:,4:8]=nq[:,4:8]
    y=t.stack(ys,1)
    success=((y[:,9,[5,9]]-target[:,None]).abs().amax(1)<=.5)&(y[:,59,5].abs()<=1)&((y[:,59,9]-target).abs()<=.5)
    metrics=dict(success=success,r600=y[:,59,5].abs(),peak=y[:,39:60,5].abs().amax(1),ctrl=ctrl,reset=reset,proj=proj,pulse=pulse,gap=gap,clamp=clamp,m600=y[:,59,9]/target)
    return pd.DataFrame({k:v.cpu().numpy() for k,v in metrics.items()}).assign(seed=seed,arm=arm,active=active,id=ix.cpu().numpy(),user=labels.user.values[ix.cpu().numpy()],amp=target.cpu().numpy())

if __name__=='__main__':
    rows=[]
    for seed in [42,43,44]:
        for arm in ['B1-base16','B1-full16','B1-full12','B1-pulse','I5','I5-local-reset','gamma1','gamma1-local-reset','A01-once','A01-clamp']:
            for active in [True,False]:
                rows.append(run(seed,arm,active))
    data=pd.concat(rows)
    data.to_csv(folder/'p7.csv.gz',index=False)
    print(data.groupby(['active','arm']).mean(numeric_only=True).round(5).to_string(),flush=True)
    labels,x,q=frozen_inputs()
    rows=[]
    for seed in [42,43,44]:
        net,stats=model896()
        net.decoder=GLMD().cuda()
        root=Path('P6B/run.LGeDBpTX') if seed==42 else P/'H'/str(seed)
        net.load_state_dict(load(root/'FT1'/'best.pt')['model'])
        net.eval()
        norm=(x-t.tensor(stats['mean']).float())/t.tensor(stats['std']).float()
        drives=t.cat([net.encode_drives(t.cat([b[:,:1],b],1).transpose(1,2).cuda()) for b in norm.split(8)])
        for active in [True,False]:
            for arm in ['I5','I5-local-reset']:
                rows.append(run(seed,arm,active,(labels,drives,q)))
    frozen=pd.concat(rows)
    assert len(frozen)==3*4*143*8
    frozen.to_csv(folder/'frozen143.csv.gz',index=False)
    print(frozen.groupby(['active','arm']).mean(numeric_only=True).round(5).to_string())
