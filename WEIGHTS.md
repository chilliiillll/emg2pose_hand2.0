# Frozen B 5s checkpoints

GRU and GPM best checkpoints are in run5/checkpoints and run_gpm5/checkpoints. The two parts of the epoch 94 B-match source checkpoint must be concatenated in order. From the repository root run

```bash
cat checkpoints/bestb.ckpt.part00 checkpoints/bestb.ckpt.part01 > checkpoints/bestb.ckpt
sha256sum -c SHA256SUMS.frozen5
export WORK="$PWD"
```

See [paired evaluation](docs/paired_5s.md) for additional inputs. The frozen 0.5s decoder checkpoints and P0 cache are separate.
