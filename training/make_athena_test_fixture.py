#!/usr/bin/env python3
"""Build the C++ parity fixture for athena's BranchStopperModelTest.

    python make_athena_test_fixture.py RUN_DIR --dump branch_dump.root --h5 branch_labels.h5 -o fixture.json

The fixture joins three things on the row keys (run, event, seed_type, seed_index, state_index):

* raw StateRecord values from the athena dump (ROOT `states` tree) plus depth and seed context;
* the label builder's feature values for the same rows (HDF5, float32), i.e. what training saw;
* a model export (export_model1c) whose h5 reference paths are included as fixture rows,
  so the C++ test can run raw record -> features -> preprocess -> GRU -> p and compare with torch.

Rows: every state of the reference paths, plus a stratified sample (state type x seed type x
stop result) so every feature branch is exercised.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

KEYS = ["run", "event", "seed_type", "seed_index", "state_index"]


def _decode(a):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


def _num(v):
    """Exact JSON value for a ROOT/HDF5 scalar (float32 written as its exact decimal)."""
    if isinstance(v, (np.floating, float)):
        return float(v)
    return int(v)


def build(run_dir, dump, h5, n_paths=6, per_stratum=6, seed=11) -> dict:
    import h5py
    import uproot
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from model1c.export import export_run

    doc = export_run(run_dir, h5=h5, n_synthetic=2, synthetic_length=12, n_h5_paths=n_paths, seed=seed)

    f = uproot.open(dump)
    st = f["states"].arrays(library="np")
    rec_cols = [c for c in f["states"].keys() if c not in KEYS[:4]]
    se = f["seeds"].arrays(library="np")
    sm = f["seed_measurements"].arrays(library="np")

    with h5py.File(h5, "r") as g:
        names = _decode(g["feature_names"][:])
        feats = g["features"][:]
        hk = np.stack([g["keys"][k][:].astype(np.int64) for k in KEYS], 1)
        depth = g["labels"]["depth"][:].astype(np.int64)

    dk = np.stack([st[k].astype(np.int64) for k in KEYS], 1)
    dump_row = {tuple(k): i for i, k in enumerate(dk.tolist())}
    h5_row = {tuple(k): i for i, k in enumerate(hk.tolist())}
    if len(dump_row) != len(dk) or len(h5_row) != len(hk):
        raise ValueError("row keys are not unique")

    # rows: reference paths first, then the stratified sample
    chosen, paths = [], []
    for s in doc["reference"]["sequences"]:
        if "keys" not in s:
            continue
        idx = []
        for k in s["keys"]["rows"]:
            if tuple(k) not in h5_row or tuple(k) not in dump_row:
                raise ValueError(f"reference key {k} missing from the dump or the h5 file")
            idx.append(len(chosen))
            chosen.append(tuple(k))
        paths.append({"reference": s["name"], "rows": idx})
    rng = np.random.default_rng(seed)
    kind = st["is_measurement"] * 1 + st["is_outlier"] * 2 + st["is_hole"] * 4
    strata = np.stack([kind, st["seed_type"], st["stop_result"]], 1)
    taken = set(chosen)
    for s in np.unique(strata, axis=0):
        rows = np.flatnonzero((strata == s).all(1))
        for r in rng.choice(rows, size=min(per_stratum, len(rows)), replace=False):
            k = tuple(dk[r].tolist())
            if k not in taken and k in h5_row:
                taken.add(k)
                chosen.append(k)
    # extremes of the angle-dependent features
    for col in ("filt_theta", "filt_phi", "filt_qop", "chi2"):
        for r in (int(np.argmin(st[col])), int(np.argmax(st[col]))):
            k = tuple(dk[r].tolist())
            if k not in taken and k in h5_row:
                taken.add(k)
                chosen.append(k)

    seed_row = {tuple(int(se[c][i]) for c in KEYS[:4]): i for i in range(len(se["run"]))}
    nmeas: dict = {}
    for i in range(len(sm["run"])):
        k = tuple(int(sm[c][i]) for c in KEYS[:4])
        nmeas[k] = nmeas.get(k, 0) + 1
    seed_cols = ["init_pt", "init_eta", "init_phi", "init_theta", "init_qop", "init_loc0", "init_loc1"]

    rec_rows, seed_rows, exp_rows, depths = [], [], [], []
    for k in chosen:
        d, h = dump_row[k], h5_row[k]
        rec_rows.append([_num(st[c][d]) for c in rec_cols])
        sk = k[:4]
        si = seed_row[sk]
        seed_rows.append([int(k[2])] + [_num(se[c][si]) for c in seed_cols] + [nmeas.get(sk, 0)])
        exp_rows.append([float(v) for v in feats[h]])
        depths.append(int(depth[h]))

    return {
        "fixture_format": "branch-stopper-cpp-fixture", "fixture_version": 1,
        "model_export": doc,
        "record_columns": rec_cols,
        "seed_columns": ["seed_type"] + seed_cols + ["n_meas"],
        "feature_names": names,
        "keys": [list(k) for k in chosen],
        "records": rec_rows, "seeds": seed_rows, "depth": depths, "expected_features": exp_rows,
        "paths": paths,
        "sources": {"dump": Path(dump).name, "h5": Path(h5).name, "run_dir": Path(run_dir).name},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--dump", required=True)
    ap.add_argument("--h5", required=True)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--n-paths", type=int, default=6)
    ap.add_argument("--per-stratum", type=int, default=6)
    args = ap.parse_args(argv)
    fx = build(args.run_dir, args.dump, args.h5, args.n_paths, args.per_stratum)
    Path(args.output).write_text(json.dumps(fx, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"wrote {args.output}: {len(fx['keys'])} rows, {len(fx['paths'])} paths, "
          f"{Path(args.output).stat().st_size / 1024:.0f} KiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
