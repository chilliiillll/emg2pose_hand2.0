"""Run from screen50. Lift occurs after scoring the frame at lift_ms."""
from p11_cd import Decoder, GRU512, P, amp, ids, load, np, output, pd, smooth, t

folder = P / 'projection_lift'
local_index = slice(362, 468)


def evaluate(seed, arm, active, lift, *, selections=None, destination=None, audit=None):
    trial_ids = ids if selections is None else ids[selections]
    target_amp = amp if selections is None else amp[selections]
    destination = folder if destination is None else destination
    local = arm != 'I4-16'
    path = P / 'H' / str(seed) / ('FT1' if local else 'B1')
    model = (Decoder() if local else GRU512()).cuda().eval()
    model.load_state_dict(load(path / 'decoder.pt'))
    control = load(path / 'C.pt').cuda()
    drive, q = [v.cuda() for v in load(path / 'test.pt')]
    if local:
        index_basis = t.linalg.qr(model.out_w[1].double()).Q.float()
    else:
        w = model.head.weight
        other_basis = t.linalg.qr(t.cat([w[:4], w[12:]]).T.double()).Q.float()
        guard_basis = t.linalg.qr(t.cat([w[:8], w[12:]]).T.double()).Q.float()

    def tick(state, x, feedback):
        prev, hidden = state
        if local:
            g = model.global_cell(t.cat([x, feedback], 1), hidden[:, :256])
            model.mode = 'global_fixed'
            return model.tick(x, prev, t.cat([g, hidden[:, 256:]], 1))
        h = model.cell(t.cat([x, feedback], 1), hidden)
        return model.head(h), h

    natural = q, q.new_zeros(len(q), control.shape[1])
    for x in drive[:, :60].unbind(1):
        natural = tick(natural, x, natural[0])
    natural = tuple(v[trial_ids] for v in natural)
    edited = middle = natural
    trace = []
    for ms in range(10, lift + 201, 10):
        x = drive[trial_ids, 59 + ms // 10]
        previous = natural
        natural = tick(previous, x, previous[0])
        guard = 400 < ms <= lift

        def controlled(state, write_index):
            fb = state[0].clone()
            fb[:, 4:12] = previous[0][:, 4:12]
            raw, hidden = tick(state, x, fb)
            error = t.zeros_like(raw)
            target = target_amp.deg2rad() * smooth(ms/100)
            if write_index and ms <= 400:
                error[:, 4:8] = (natural[0]-raw)[:, 4:8]
                error[:, 5] += target * (1-smooth(max(ms-100, 0)/300))
            if active:
                error[:, 8:12] = (natural[0]-raw)[:, 8:12]
                error[:, 9] += target
            z = error @ control
            h = (hidden + z / (z.norm(dim=1, keepdim=True)/3).clamp_min(1)).clamp(-1, 1)
            if not local:
                basis = guard_basis if guard else other_basis
                h -= ((h-natural[1]) @ basis) @ basis.T
            elif arm == 'I5-Proj' and guard:
                delta = (h-natural[1])[:, local_index]
                h[:, local_index] -= (delta @ index_basis) @ index_basis.T
            elif arm == 'I5-Reset' and ms == 400:
                h[:, local_index] = natural[1][:, local_index]
            out = output(model, h)
            if audit is not None:
                audit.append(dict(ms=ms, arm=arm, active=active, last_protected_ms=lift,
                                  edited_index_history=write_index, index_write=write_index and ms<=400,
                                  extra_guard=arm!='I5-Reset' and guard,
                                  original_12_guard=not local, reset=arm=='I5-Reset' and ms==400,
                                  pre_control_deg=(raw-natural[0])[0,5].rad2deg().item(),
                                  post_control_deg=(out-natural[0])[0,5].rad2deg().item()))
            return out, h

        edited = controlled(edited, True)
        if active and not local:
            middle = controlled(middle, False)
        ref = middle if active and not local else natural
        delta = edited[1] - ref[1]
        hidden_dist = (delta[:, local_index] if local else delta).norm(dim=1)
        trace.append(t.stack([hidden_dist, (edited[0]-ref[0])[:, 5].rad2deg(),
                              (edited[0]-natural[0])[:, 5].rad2deg()], 1))
    data = t.stack(trace).cpu().numpy()
    assert np.isfinite(data).all()
    if arm == 'I5-Reset':
        assert (data[39,:,0] == 0).all()
    prefix = f'{seed}_{arm}_{int(active)}_{lift}'
    np.savez_compressed(destination / (prefix+'.npz'), ms=np.arange(1,len(trace)+1)*10,
                        trial_id=trial_ids.cpu().numpy(), amplitude=target_amp.cpu().numpy(),
                        hidden_l2=data[:,:,0], paired_deg=data[:,:,1], natural_deg=data[:,:,2])
    last = lift//10-1
    peak = abs(data[last+1:,:,1]).max(axis=0)
    return dict(seed=seed, arm=arm, active=active, lift=lift, n=len(peak),
                hidden_at_lift=data[last,:,0].mean(), protected_deg=abs(data[last,:,2]).mean(),
                first_free_deg=abs(data[last+1,:,1]).mean(), peak_deg=peak.mean(),
                peak_gt1=(peak>1).mean(), natural_peak_deg=abs(data[last+1:,:,2]).max(axis=0).mean())


if __name__ == '__main__':
    folder.mkdir(exist_ok=True)
    rows = []
    for seed in [42,43,44]:
        for arm in ['I4-16','I5-Proj','I5-Reset']:
            for active in [False,True]:
                for lift in [500,600,800]:
                    rows.append(evaluate(seed,arm,active,lift))
            print(seed, arm, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(folder/'by_seed.csv',index=False)
    summary = frame.groupby(['arm','active','lift']).mean(numeric_only=True).drop(columns='seed')
    summary.to_csv(folder/'summary.csv')
    print(summary.round(5))
