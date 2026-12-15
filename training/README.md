# training: Model 1C (GRU branch stopper) for athena

Trains Corbin's Model 1C on the HDF5 datasets written by `/workspace/label-builder`.

```bash
pip install --user --index-url https://download.pytorch.org/whl/cpu torch==2.11.0   # or a CUDA build
pip install --user lightning==2.6.1                                                 # + h5py, numpy; uproot for compare_shadow.py
python train_model1c.py --train train_a.h5 train_b.h5 --val val.h5 --test test.h5 -o runs/m1c
python -m pytest tests          # from this directory (28 tests, ~8 s)
```

## Batch jobs with a wall-clock cap

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8    # GPU only: required by deterministic=True (untested on GPU so far)
python train_model1c.py ... -o runs/m1c --max-time 3:30            # first job
python train_model1c.py ... -o runs/m1c --max-time 3:30 --resume   # next job(s), same arguments
```

- `--max-time H:MM[:SS]` stops at the end of an epoch once the slowest epoch so far would no longer fit in the
  budget. The evaluation still runs and `metrics.json` is written, with `stop_reason: max_time` and
  `training_complete: false`. Leave room for loading and evaluation, roughly 10% of the job.
- `--resume` continues from `checkpoints/last.ckpt`, which is written after every epoch, so a job killed by the batch system loses at most
  one epoch. The optimizer, early-stopping and best-checkpoint state are all restored. Shuffling is seeded by
  (seed, epoch), so a resumed run gives bit-identical weights to an uninterrupted one (tested on CPU).
- It refuses if any argument differs from `run_config.json`, except `--max-epochs`, `--max-time`, `--threads` and
  `--accelerator`, or if an input file's contents or the refitted preprocessing changed. `--patience` can't be changed,
  because early stopping restores it from the checkpoint.
- A larger `--max-epochs` extends a run that stopped on max_epochs. A run that early-stopped is final: resuming it
  only re-runs the evaluation, which is useful if the job was killed during evaluation.
- The tqdm bar is off when stderr isn't a terminal (`--progress-bar auto`, the default; also `on`/`off`), so a
  redirected log gets one `epoch i/N: train_loss … val_loss … val_auroc … (s)` line per epoch.
- Each attempt logs to a new `logs/version_N/`. `metrics.json["attempts"]` lists the attempts that completed.

## Model and training (Corbin's choices kept as defaults)

| | |
|---|---|
| model | 1-layer GRU, hidden 32, `p_safe = sigmoid(w.h_t + b)`, h_0 = 0 |
| preprocessing | TRAIN only: clip to TRAIN min/max, standardize; binary features passed through; std = 1 if constant |
| loss / opt | BCE, mean over target rows; Adam lr 1e-3 |
| schedule | max 30 epochs, early stopping on `val_loss` (patience 3), best checkpoint by `val_loss` |
| seed | 123, `deterministic=True` |
| features | `--features corbin` (default): the 50 ITk equivalents of his 56 (list in `model1c/data.py`); `all`; or a file |

## Differences from Corbin (deliberate)

- **Label:** `--label y_desc` (default, see PROJECT_KNOWLEDGE.md). `y_corbin_dk` / `y_corbin_d` reproduce his;
  rows with -1 are excluded. Only `eligible` rows (existing stopper said Continue) are targets.
- **All TRAIN targets are used.** He sampled 1/128 for cost. `--train-target-fraction 0.0078125` reproduces that
  (a deterministic hash of the row keys).
- **Batching by path.** A GRU is causal, so one run over a root→leaf path gives the exact output for every state on
  it. Each row is owned by one path (follow the first child at forks), and the loss mask picks the targets the path
  owns. This is identical to his one-sequence-per-target batches (checked by
  `test_path_outputs_equal_per_target_sequences`), but it avoids re-reading histories. `--batch-size` counts paths;
  at cutoff 1 there are about 8 targets per path.
- Feature set: no `source_link_*` (arbitrary ids), `holes_left`/`outliers_left` instead of `too_many_*`.

## Inputs

- Four label-builder files: TRAIN×2 (concatenated), VALIDATION, TEST. The script checks that `(run, event)` is
  disjoint across all of them, that `feature_names` match, and that `numMeasurementsCutOff` agrees.
- TEST is only used for the final evaluation with the best checkpoint.

## Outputs (`-o DIR`, must not exist unless `--resume`)

- `checkpoints/` (best + last), `logs/` (CSV per epoch, one version per attempt);
- `run_config.json` (args + input digests, checked by `--resume`), `fit_state.json` (how fitting ended);
- `model1c_best.pt`: `{state_dict, features, hidden_size}` for export;
- `preprocessing.json`: features, binary flags, min/max/mean/std (everything inference needs);
- `predictions_{val,test}.npz`: `p_safe` for every row, plus keys, eligible and label;
- `metrics.json`: args, input digests, data counts, `stop_reason`, `training_complete`, `attempts`, loss, AUROC, per-threshold metrics.

## Per-threshold evaluation

- `row_tpr` / `row_fpr`: the fraction of positive / negative target rows with `p ≥ thr`.
- **Stopping simulation** on the OFF trees: the first eligible state with `p ≥ thr` stops its branch and everything below it.
  - `states_saved_frac` = (stopper calls below the stop points) / (all stopper calls), a proxy for CKF work;
  - `selected_lost_frac` = (final selected tracks cut) / (all selected).
- This simulation ignores feedback (seed dedup un-skipping seeds, brem reruns), so the real effect needs an athena run.

## Export for athena (`export_model1c.py`)

```bash
python export_model1c.py runs/m1c -o model1c.json --h5 test.h5     # --h5 optional, adds real reference paths
```

Writes one self-contained JSON file (format `athena-branch-stopper-gru` v1) that the C++ stopper reads at initialize:
`features` (input order), `preprocessing` (binary flags, min/max/mean/std), `model` (GRU weights in PyTorch layout,
gates r,z,n, row-major flat float32 lists that round-trip exactly), `reference` (raw-feature sequences with the
PyTorch logits/p_safe, for C++ parity tests; `--h5` paths also carry their row keys) and `provenance` (sha256 of the
run files, training args, metrics). The module docstring of `model1c/export.py` spells out the inference recipe.
The exporter cross-checks an independent step-by-step numpy GRU against torch (|dlogit| ≤ 1e-5) and refuses otherwise.

## C++ parity fixture (`make_athena_test_fixture.py`)

```bash
python make_athena_test_fixture.py RUN_DIR --dump branch_dump.root --h5 branch_labels.h5 \
    -o ../athena/Tracking/Acts/ActsTrackReconstruction/test/data/BranchStopperFixture.json --n-paths 5 --per-stratum 4
```

This regenerates the fixture for athena's `BranchStopperModelTest`. It holds real dump rows (raw `StateRecord`, depth, seed context)
joined by key with the label builder's feature values, a stratified sample over state type × seed type × stop result,
plus a model export whose reference paths are included as rows. The committed fixture uses a hidden-8 model trained
for 2 epochs on the 5-event dump (379 KiB). Regenerate it whenever `branchlabels/features.py` or the export format changes.

## Checking athena's shadow mode (`compare_shadow.py`)

```bash
python compare_shadow.py model1c.json shadow_labels.h5 shadow_dump.root
```

Run athena with `mlBranchStopperModelFile=model1c.json` (shadow mode, the default) and `branchDumpFile`. Then run the label
builder on that dump. The script re-runs the GRU in numpy over every root→state history, using the h5 features and parents,
and compares the result with the `ml_p_safe` that athena wrote, joined by key. It checks that exactly the eligible rows were
scored, the maximum |dp| (tolerance `--tol`, default 1e-5) and the decision agreement at the threshold. Exit code 1 on any mismatch.

## Seed-filter baseline (`train_seedfilter.py`)

```bash
python train_seedfilter.py --data seeds_*.h5 -o runs/sf --features base   # or all / comma list
python train_seedfilter.py --train a.h5 b.h5 --val v.h5 --test t.h5 -o runs/sf   # split by file (paired with model1c)
```

A plain-torch MLP (2×64), split by a hash of (run, event) or by file (refuses events shared between splits), with the same TRAIN clip+standardize as model1c. `metrics.json` has the test AUC
(overall and per seed type), single-feature AUCs, and a working-point table (drop fraction, CKF states saved, selected
tracks lost, PPP/SSS) plus a "drop all SSS" reference. Tests: `tests/test_seedfilter.py`.
