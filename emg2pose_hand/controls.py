"""Five-second frozen electrode ablations."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from .models import CNNHand
from .objectives import control, match_states, natural


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["hyper_parameters"]["config"]
    model = CNNHand(**cfg["model"])
    model.load_state_dict({k[6:]: v for k, v in ck["state_dict"].items() if k.startswith("model.")})
    return model.to(device).eval(), ck


def cache(folder, device):
    blocks = sorted(folder.glob("[0-9]*.pt"), key=lambda f: int(f.stem))
    last = blocks[-1]
    n = int(last.stem) + len(torch.load(last, weights_only=True, map_location="cpu")[0])
    u = torch.empty(n, 500, 40, device=device)
    y = torch.empty(n, 500, 20, device=device)
    i = 0
    for path in blocks:
        x, q = torch.load(path, weights_only=True, map_location="cpu")
        if int(path.stem) != i or x.shape != (len(x), 500, 40) or q.shape != (len(x), 500, 20):
            raise ValueError(f"Invalid or missing shard at {i}: {path}")
        u[i:i+len(x)], y[i:i+len(x)] = x, q
        i += len(x)
    return u, y


@torch.no_grad()
def validate(decoder, drives, poses, batch):
    decoder.eval()
    total = 0.
    for x, y in zip(drives.split(batch), poses.split(batch)):
        pred = decoder(x, y[:, 0])["angles"]
        total += (pred[:, 1:] - y[:, 1:]).abs().rad2deg().sum().item()
    return total / poses[:, 1:].numel()


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("--root", type=Path, required=True, help="electrode5 directory")
    parser.add_argument("--config", type=Path, default=Path("config/controls.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/controls"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    weights = cfg["arms"][args.arm]
    torch.manual_seed(cfg["seed"])
    run = args.out / args.arm
    run.mkdir(parents=True, exist_ok=args.resume)
    source = args.root / "gru/checkpoints/best.ckpt"
    model, base = load_model(source, args.device)
    params = base["hyper_parameters"]["config"]["model"]
    if not (params["encoder_kwargs"]["electrode_projection"] and params["history_samples"] == 400
            and params["decoder_type"] == "gru" and params["decoder_kwargs"]["hidden_size"] == 128
            and params["output_stride"] == 20 and params["dt"] == .01):
        raise ValueError("Expected the 200 ms electrode GRU-128 cache source")
    model.encoder.requires_grad_(False)
    decoder = model.decoder
    opt = torch.optim.AdamW(decoder.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    start, best = 0, float("inf")
    spec = dict(config=cfg, arm=args.arm, source=str(source.resolve()),
                sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    if args.resume:
        last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
        if last["spec"] != spec:
            raise ValueError("Resume configuration changed")
        decoder.load_state_dict(last["decoder"])
        opt.load_state_dict(last["optimizer"])
        start, best = last["epoch"], last["best"]
    (run / "config.json").write_text(json.dumps(spec, indent=2))
    root = args.root / "screen50"
    if (root / "incomplete").exists():
        raise ValueError("Cache generation is incomplete")
    manifest = root / "manifest.json"
    if manifest.exists():
        meta = json.loads(manifest.read_text())
        if meta["sha256"] != spec["sha256"]:
            raise ValueError("Cache source checkpoint changed")
    else:
        print("Using legacy cache without a source fingerprint", flush=True)
    u, y = cache(root / "train", args.device)
    val = cache(root / "val", args.device)
    if manifest.exists() and (len(u), len(val[0])) != (meta["train"], meta["val"]):
        raise ValueError("Cache sizes changed")
    if weights:
        pairs = torch.load(root / "pairs.pt", weights_only=True, map_location="cpu")
        partners = match_states(pairs, y[:, 60].cpu(), cfg["min_state_rms_deg"])
        valid = partners >= 0
        if not valid.any():
            raise ValueError("No matched training states")
        pairs, partners = pairs[valid].to(args.device), partners[valid].to(args.device)
    for epoch in range(start, cfg["epochs"]):
        decoder.train()
        rng = torch.Generator().manual_seed(cfg["seed"] + epoch)
        order = torch.randperm(len(u), generator=rng)
        for idx in order.split(cfg["batch"]):
            idx = idx.to(args.device)
            opt.zero_grad(set_to_none=True)
            t = y[idx]
            loss = natural(decoder(u[idx], t[:, 0])["angles"], t, cfg)
            if weights:
                ids = torch.randint(len(pairs), (cfg["pairs"],), generator=rng).to(args.device)
                terms = control(decoder, u, y, pairs[ids], cfg,
                                partners[ids] if weights.get("consistency") else None)
                loss = loss + sum(w * terms[k] for k, w in weights.items())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        score = validate(decoder, *val, cfg["batch"])
        print(epoch + 1, "val/mae_deg", score, flush=True)
        if score < best:
            best = score
            save(dict(state_dict={"model." + k: v.cpu() for k, v in model.state_dict().items()},
                      normalization=base["normalization"], hyper_parameters=base["hyper_parameters"],
                      controls=spec, epoch=epoch+1, mae_deg=best), run / "best.ckpt")
        save(dict(epoch=epoch+1, best=best, decoder=decoder.state_dict(),
                  optimizer=opt.state_dict(), spec=spec), run / "last.pt")
