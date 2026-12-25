from p11_cd import GRU512, P, amp, ids, load, np, pd, score, smooth, t


def evaluate(seed, active, arm):
    path = P / 'H' / str(seed) / 'B1'
    model = GRU512().cuda().eval()
    model.load_state_dict(load(path / 'decoder.pt'))
    control = load(path / 'C.pt').cuda()
    u, q = [v.cuda() for v in load(path / 'test.pt')]
    weight = model.head.weight
    protected = t.linalg.qr(t.cat([weight[:4], weight[12:]]).T.double()).Q.float()
    index = t.linalg.qr(weight[4:8].T.double()).Q.float()
    h = q.new_zeros(len(q), 512)
    for x in u[:, :60].unbind(1):
        h = model.cell(t.cat([x, q], 1), h)
        q = model.head(h)
    natural_q = q = q[ids]
    natural_h = h = h[ids]
    total = amp * 0
    window = amp * 0
    reset_cost = amp * 0
    trace = []
    for j in range(140):
        x = u[ids, 60+j]
        fb = q.clone()
        fb[:, 4:12] = natural_q[:, 4:12]
        natural_h = model.cell(t.cat([x, natural_q], 1), natural_h)
        natural_q = model.head(natural_h)
        h = model.cell(t.cat([x, fb], 1), h)
        raw = model.head(h)
        if j == 40:
            raw410 = (raw[:, 9] - natural_q[:, 9]).rad2deg() / amp
        v = amp.deg2rad() * smooth((j+1)/10)
        error = t.zeros_like(raw)
        if j < 40:
            error[:, 4:8] = (natural_q-raw)[:, 4:8]
            error[:, 5] += v * (1 if j < 10 else 1-smooth((j-9)/30))
        if j < 10 or active:
            error[:, 8:12] = (natural_q-raw)[:, 8:12]
            error[:, 9] += v
        z = error @ control
        edited = (h + z/(z.norm(dim=1, keepdim=True)/3).clamp_min(1)).clamp(-1, 1)
        corr = ((edited-natural_h) @ protected) @ protected.T
        effort = (edited-h).norm(dim=1)
        total += effort + corr.norm(dim=1)
        if 39 <= j <= 59:
            window += effort
        h = edited-corr
        q = model.head(h)
        if j == 39 and arm != 'I4':
            before = h
            if arm == 'Subspace':
                h = h - ((h-natural_h) @ index) @ index.T
                q = model.head(h)
            else:
                h = natural_h.clone()
                q[:, 4:8] = natural_q[:, 4:8]
                if arm == 'Full-read':
                    q[:, 8:12] = natural_q[:, 8:12]
            reset_cost = (h-before).norm(dim=1)
            total += reset_cost
        trace.append((q-natural_q).rad2deg())
    y = t.stack(trace, 1)
    df = score(y, 'B1', arm, active, total).assign(seed=seed)
    mid = y[:, :, 9]
    retention = mid / amp[:, None]
    metrics = dict(raw410=raw410, ctrl=window, reset=reset_cost,
                   dip=(amp.abs()[:,None]-mid[:,39:60]*amp.sign()[:,None]).amax(1).clamp_min(0),
                   jump=mid[:,38:60].diff().abs().amax(1),
                   jerk=mid[:,36:60].diff(n=3).abs().amax(1)/.01**3,
                   rebound=y[:,59,5].abs()>1)
    for j in range(39,60):
        metrics[f'ms{10*(j+1)}'] = retention[:,j]
    for j in [39,40,59]:
        metrics[f'collapse{10*(j+1)}'] = retention[:,j].abs() <= .1
    return df.assign(**{k:v.cpu().numpy() for k,v in metrics.items()})


if __name__ == '__main__':
    folder = P/'I4-reset'
    folder.mkdir(exist_ok=True)
    rows = []
    for seed in [42,43,44]:
        for active in [True,False]:
            for arm in ['I4','Full-keep','Full-read','Subspace']:
                rows.append(evaluate(seed, active, arm))
    data = pd.concat(rows, ignore_index=True)
    assert len(data) == 38400 and np.isfinite(data.select_dtypes('number')).all().all()
    data.to_csv(folder/'trials.csv.gz',index=False)
    summary = data.groupby(['seed','active','mode']).mean(numeric_only=True)
    summary.to_csv(folder/'summary.csv')
    print(summary.loc[(slice(None),True,'I4'), ['success','r600']])
