# GLMD phase C

Run from electrode5/screen50 with the epoch 46 evaluation cache, control46/scale.pt,
960 G5 shards and G7/F_local_{5,10,20}.pt under glmd/control46 (evaluation cache
under glmd/evaluation). Use bash run_phase_c.sh with two visible CUDA devices.
It prints a new log directory with pid, per-job logs and exit codes. Running again
replaces phase C outputs. Existing motion shards are reused.

- control46.py adds G5 --motion. It repeats the original optimization on heldout
  index, 10 frames, six modes and both schedules. Retains all four restarts.
- g7.py supplies the original reference generation. g8.py replays IM, checks the
  cached angles and uses only natural and edited states online. Middle MCP is
  actively maintained. M is offline only. A is immediate, B linear, C cosine,
  D quintic, E tests nine fractions of the linear increment with a 1 degree
  budget. E can extend beyond the requested window. over1 measures violations
  during the first 500 ms. remaining tracks unapplied scheduled recovery.
- phase_c.py runs G9 with the analytic local readout Jacobian, ridge 1e-6 and
  standardized norm cap 3. Latency includes synchronized single-sample decoder
  control and reference updates, excluding EMG encoding and rendering.
- glmd_v2.py freezes epoch 46 and trains rank 4 and 8 controllers with and
  without global edits. The first axis starts from the readout Jacobian.
  Each run uses 250 AdamW updates on original records with seed 42. Heldout
  evaluation covers 100 records x 5 fingers x 8 signed amplitudes. Reach,
  hold and quintic recovery each last 100 ms. Checkpoints contain controller
  weights only. This is a first single-seed experiment.
- phase_cpu.py uses 16 workers. G5 selects minimum objective per restart group.
  Paired 5000-draw intervals use equal weights per record or user. Motion RMS
  derivatives use 10 ms differences over 100 ms control and 500 ms release.
  outside uses empirical original-reference extrema, not anatomical limits.
  G4 and G6 tables report means by case and source.

Aggregate results are in phase_c_results. Full cases, checkpoints and caches
stay under glmd/control46. Angles are degrees in reports. Hit rates are
fractions and retention is percent.
