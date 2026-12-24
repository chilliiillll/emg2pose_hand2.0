import torch


def natural(p, y, cfg, dt=.01):
    e = p - y
    a = e[:, 1:].square()
    v = ((p.diff(dim=1) - y.diff(dim=1)) / dt).square()
    loss = cfg["angle_weight"] * a + cfg["velocity_weight"] * v
    if cfg.get("event_weighting") or cfg.get("disp_200ms_weight"):
        if dt != .01 or y.size(1) <= 20:
            raise ValueError("200 ms objectives require >20 frames at 100 Hz")
        if cfg.get("event_weighting"):
            delta = (y[:, 20:] - y[:, :-20]).abs().rad2deg()
            bins = torch.bucketize(delta, y.new_tensor([5., 20., 45.]), right=True)
            w = torch.ones_like(a)
            w[:, 19:] = y.new_tensor([1., 1.5, 2., 3.])[bins]
            loss = (loss * w).sum() / w.sum()
        if cfg.get("disp_200ms_weight"):
            loss = loss + cfg["disp_200ms_weight"] * (e[:, 20:] - e[:, :-20]).abs().mean()
    return loss.mean() + cfg.get("angle_mae_weight", 0) * e[:, 1:].abs().mean()


def match_states(pairs, poses, minimum):
    """Match distinct hold windows already validated for the same donor, joint and sign."""
    groups = {}
    for i, (a, b, j, s) in enumerate(pairs.tolist()):
        groups.setdefault((b, j, s), []).append(i)
    partner = torch.full((len(pairs),), -1, dtype=torch.long)
    for ids in groups.values():
        if len(ids) < 2:
            continue
        q = poses[pairs[ids, 0]].rad2deg()
        for start in range(0, len(ids), 128):
            distance, index = torch.cdist(q[start:start+128], q).max(1)
            valid = distance >= minimum * q.size(1)**.5
            partner[torch.tensor(ids[start:start+128])[valid]] = pairs[torch.tensor(ids)[index[valid]], 0]
    return partner


def control(decoder, u, y, pairs, cfg, partner=None):
    a, b, j, sign = pairs.T
    x = u[a, 60:81]
    alpha = torch.linspace(0, 1, 5, device=u.device)[None, :, None, None]
    mixed = torch.lerp(x[:, None], u[b, None, 60:81], alpha)
    if partner is not None:
        # Hold the complete future drive sequence fixed while changing the recurrent state.
        a = torch.cat([a, partner])
        mixed = mixed.repeat(2, 1, 1, 1)
    state = decoder(u[a, :61], y[a, 0])
    q = state["angles"][:, -1].repeat_interleave(5, 0)
    h = state["final_hidden"].repeat_interleave(5, 0)
    z = decoder(mixed.flatten(0, 1), q, hidden=h)["angles"][:, 10::10].reshape(-1, 5, 2, 20)
    delta = (z - z[:, :1]).rad2deg()
    terms = {}
    if partner is not None:
        delta, second = delta.chunk(2)
        terms["consistency"] = (delta[:, 1:] - second[:, 1:]).abs().mean()
    target = delta.gather(3, j[:, None, None, None].expand(-1, 5, 2, 1)).squeeze(-1)
    target = target * sign[:, None, None]
    terms["mono"] = (cfg["margin_deg"] - target.diff(dim=1)).relu().mean()
    terms["direction"] = (alpha[0, 1:, 0, 0, None] * cfg["direction_deg"] - target[:, 1:]).relu().mean()
    other = torch.arange(20, device=u.device)[None, :] // 4 != j[:, None] // 4
    terms["selectivity"] = (delta[:, 1:].abs() * other[:, None, None]).sum(-1).mean() / 16
    return terms
