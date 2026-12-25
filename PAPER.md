# Tracking and local editing protocol

Run `python -m unittest discover -s tests` from the repository root.
Keep the root package and historical research snapshots in separate processes.
Record the commit, environment, GPU, metadata and checkpoint SHA-256 hashes,
seed, split counts and excluded sessions with each run. Keep raw data private.

## Tracking

Use the screen50 working directory under research/electrode5. Supply the
official upstream tree under P6/upstream, tracking checkpoint, dataset,
normalization and frozen 896, B1 and GLMD weights. Run `python p6.py 0`
and `python p6.py 1` on the respective CUDA devices in a fresh workspace.
Read P6_aligned shards only. Official predictions end at 4.99 s and hold
the final pose. Local predictions include the 5 s endpoint. Both use
10,000 samples from 0 through 4.9995 s. V2 here checks backbone equivalence.
Report tracking with ground-truth initialization separately from regression.
The horizon diagnostic excludes initialization and averages within sessions.

## Editing

After locking GLMD, run `python gleval.py prepare` once in a fresh workspace.
For each split, seed 42 samples up to 800 recordings and selects 100 with
the smallest candidate motion ranges. This measures low-motion editing only.
Calibration uses training recordings only. All 158 training users also
appear in test, so editing evaluation excludes seen users and draws from
the 20 unseen users. Report actual selected counts. Only rows 100 through 199
are held-out outcomes. Use glmd/evaluation/strict and glmd/control46_strict
for control46 and glmd_v2. Never reuse legacy scales or controllers.

## Reporting

Freeze hyperparameters on validation. For each generalization group pair
identical sessions, average within user then across seeds 42, 202 and 11,
and pass one candidate-minus-baseline difference per user to paper_eval.paired_ci
for a 20,000-draw percentile 95% interval. Report degrees, edit success,
spillover, recovery and synchronized latency separately. Historical scores
are exploratory. New runs, landmark and excursion metrics, and independent
replication remain outstanding.
