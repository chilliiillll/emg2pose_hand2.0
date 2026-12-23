# GLMD experiment archive, 2026-12-23

The source snapshot uses the original cpu5s directory layout. Start in electrode5/screen50. GLMD combines a frozen 896 ms encoder, a 256-unit global GRU and five 106-unit local GRUs. The training run used 50 epochs, AdamW, learning rate 0.0003, global batch 256 and seed 42. Validation selected epoch 46.

- glmd/evaluation/locked.pt contains the selected decoder. See glmd/metrics.jsonl for the training history.
- The 896 ms encoder is in ../e2e896/checkpoints. Legacy checkpoints include model tensors and inference settings. Optimizer state and recording lists are excluded.
- glmd/evaluation contains aggregate metrics and paired bootstrap estimates. The tracking JSON files contain MAE by generalization split. Bootstrap estimates average recordings within users.
- glmd/control46 contains G4 and G6 summaries and an in-progress G5 snapshot. G5 batch names encode joint, mode, single intervention flag, frame count and first state index. Missing batches have no reported result.
- SHA256SUMS covers exported code, weights and metrics. Exports have new file hashes. The original training scripts contain local paths and the original checkpoint hash. Review these before reuse.

Raw signals, subject-level trajectories, per-recording caches and original participant identifiers are excluded. Full replay requires the original dataset, regenerated caches and the local environment.
