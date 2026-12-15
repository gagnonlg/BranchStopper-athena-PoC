# label-builder

Stage 2 of the athena branch-stopper dataset: reads the ROOT dump written by
`TrackFindingAlg` (`branchDumpFile`) and writes labels + features as HDF5.

```bash
pip install uproot h5py pytest        # numpy, pandas assumed
python build_labels.py branch_dump.root -o branch_labels.h5
python build_labels.py branch_dump.root --check-only          # checks + JSON summary only
python build_labels.py dump.root --ambi ambi_dump.root -o out.h5   # OUTSIDE_TF (doAmbiguityResolution=True)
python -m pytest tests                                        # from this directory
```

- **Exit codes:** 0 = OK, 1 = consistency checks failed (no output is written unless `--no-strict` is given), 2 = unusable input.
- **Memory:** processing goes `--events-per-chunk` events at a time (default 10, about 1.3 GB peak at ttbar mu=200).
  Output goes to a temp file and is renamed only on success.

## Output (`.h5`)

| dataset | shape | content |
|---|---|---|
| `features` | [N, F] float32 | one row per first-pass stopper call (= `states` row) |
| `feature_names`, `categorical_features` | [F] | column names; integer-ID columns a model should embed |
| `parent_row` | [N] int64 | row of the parent state, -1 = root (rebuild histories for sequence models) |
| `keys/*` | [N] | run, event, seed_type, seed_index, state_index, measurement_index (for truth matching) |
| `labels/*` | [N] | see below |
| attrs | | `meta` (dump config JSON), `summary` (JSON), `label_doc`, `feature_doc`, `builder_version` |

Labels (definitions in `branchlabels/labels.py` and in `PROJECT_KNOWLEDGE.md`):
- `eligible`: the existing stopper returned Continue. Train only on these rows.
- `y_desc` is the primary label. 1 = no descendant branch ends in the final track collection, so it is safe to stop.
- `y_corbin_dk` and `y_corbin_d`: Corbin-style labels with STOPSET = {Drop, Keep} and {Drop}. -1 = excluded.
- `existing_stop`, `final_selected`, `eventually_stop_dk`, `eventually_stop_d`: Corbin's three flags.
- `n_desc_{terminal,selected,drop,keep,natural,lost}`, `n_desc_states` (CKF work saved by stopping here),
  `height`, `depth`, `term` (how the branch ending at this row ended, if it ends here).

## Checks (fail loudly)

- Tree structure: parents exist, there are no cycles, children are recorded after their parent, stopped states have no
  children, and there is at most 1 child per state when `numMeasurementsCutOff = [1]`.
- Tips: every first-track tip is a leaf state, and its end type matches the stopper result. Every Keep is returned.
  There are no unexplained leaves (only CKF-error seeds may lose branches).
- Candidates map to tips, and accepted candidates have unique output indices.
- Per-seed and per-event counters match the rows. The accepted (DURING_TF) or selected (END_OF_TF) count equals
  `n_output_tracks`. OUTSIDE_TF is joined with the ambiguity dump.
- Every float value is finite.

## Tests

- `tests/test_labels.py`, `tests/test_checks.py`: synthetic trees (chain, fork, Corbin's ambiguous cases,
  CKF error, stitched candidates, OUTSIDE_TF join) and one test per check.
- `tests/test_io.py`:
  - compiles `tests/cpp/write_fixture.cxx` against the athena `BranchDumpWriter` and round-trips it
    through ROOT → reader → builder → HDF5, both chunked and whole;
  - if `/workspace/branch_dump.root` exists, checks the totals against ActsTrackFindingAlg's statistics table.
  - Override paths with `ACTSTRACKRECO_SRC` and `BRANCH_DUMP_5EVT`.

## Troubleshooting: `[Errno 524] unable to lock file`

The output filesystem doesn't support the file locking HDF5 uses (common on FUSE/EOS/some AFS mounts).
Check a directory with `python lock_check.py DIR [DIR ...]`. If it fails, write the output elsewhere or set
`HDF5_USE_FILE_LOCKING=FALSE` (safe here: only one writer per output file).

## Seed table (seed-filter model)

```bash
python build_seed_table.py branch_dump.root -o seeds.h5          # + --ambi for OUTSIDE_TF
python build_seed_table.py dump.root --no-context -o seeds.h5    # if branchDumpSeedFraction < 1
```

One row per `seeds` row (all statuses). The definitions are in the `branchlabels/seeds.py` docstring, which is also stored in the h5 `label_doc` attr.
- Train on `labels/trainable == 1` (sampled and status OK). The target is `labels/y_safe`: 1 = the seed gives no final track. `labels/n_states` is the CKF cost.
- `base` features = exactly `BranchStopperML::SeedContext`, which athena already computes. `ctx_*` = measurement sharing with other
  seeds of the event: computable before the seed loop, but **not in C++ yet**. Never use `states`-tree quantities (they only exist after the CKF).
- The same consistency checks as `build_labels.py` run on every block. Tests: `tests/test_seeds.py`.
