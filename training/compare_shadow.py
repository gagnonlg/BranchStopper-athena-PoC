#!/usr/bin/env python3
"""Compare athena's shadow-mode ML scores with the Python model, row by row.

    python compare_shadow.py MODEL.json LABELS.h5 DUMP.root [--threshold 0.99]

DUMP.root: a branch dump written with mlBranchStopperModelFile=MODEL.json in shadow mode
           (states.ml_p_safe filled; -1 where not scored).
LABELS.h5: the label builder output for that same dump (it supplies the features as
           training saw them, and the parent links).

The GRU is re-run in float64 numpy (model1c.export.gru_reference math, batched by depth)
over every root->state history. Its p_safe is compared with ml_p_safe on every scored row.
Exit code 1 if any row differs by more than --tol, or if the set of scored rows is not
exactly the set of rows that the standard stopper let continue.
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


def gru_forest(x: np.ndarray, parent: np.ndarray, depth: np.ndarray, m: dict) -> np.ndarray:
    """p_safe for every row of a forest (x preprocessed [N, F]; parents precede children)."""
    H, F = m["hidden_size"], m["input_size"]
    wih = np.asarray(m["weight_ih"], np.float64).reshape(3 * H, F)
    whh = np.asarray(m["weight_hh"], np.float64).reshape(3 * H, H)
    bih = np.asarray(m["bias_ih"], np.float64)
    bhh = np.asarray(m["bias_hh"], np.float64)
    hw = np.asarray(m["head_weight"], np.float64)
    hb = float(m["head_bias"])
    sig = lambda v: 1.0 / (1.0 + np.exp(-v))  # noqa: E731
    h = np.zeros((len(x), H))
    for d in range(int(depth.max()) + 1):
        rows = np.flatnonzero(depth == d)
        hp = np.zeros((len(rows), H)) if d == 0 else h[parent[rows]]
        gi = x[rows].astype(np.float64) @ wih.T + bih
        gh = hp @ whh.T + bhh
        r = sig(gi[:, :H] + gh[:, :H])
        z = sig(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        h[rows] = (1 - z) * n + z * hp
    return sig(h @ hw + hb)


def compare(model_json, h5, dump, threshold=None, tol=1e-5) -> dict:
    import h5py
    import uproot
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from model1c.data import Preprocessor
    from model1c.export import load_export

    doc = load_export(model_json)
    feats = doc["features"]
    pp = doc["preprocessing"]
    prep = Preprocessor(feats, pp["binary"], *(np.asarray(pp[k], np.float64) for k in ("minimum", "maximum", "mean", "std")))

    with h5py.File(h5, "r") as f:
        names = _decode(f["feature_names"][:])
        x = f["features"][:][:, [names.index(n) for n in feats]].astype(np.float32)
        parent = f["parent_row"][:].astype(np.int64)
        depth = f["labels"]["depth"][:].astype(np.int64)
        eligible = f["labels"]["eligible"][:].astype(bool)
        hk = np.stack([f["keys"][k][:].astype(np.int64) for k in KEYS], 1)
    prep.transform_(x)
    p_py = gru_forest(x, parent, depth, doc["model"])

    t = uproot.open(dump)
    meta = json.loads(str(t["meta"]))
    st = t["states"].arrays(KEYS + ["ml_p_safe"], library="np")
    dk = np.stack([st[k].astype(np.int64) for k in KEYS], 1)
    order = {tuple(k): i for i, k in enumerate(dk.tolist())}
    idx = np.array([order[tuple(k)] for k in hk.tolist()])
    p_cpp = st["ml_p_safe"][idx].astype(np.float64)

    scored = p_cpp >= 0
    diff = np.abs(p_cpp - p_py)[scored]
    thr = threshold if threshold is not None else meta.get("ml_branch_stopper_threshold", 0.99)
    res = {
        "rows": int(len(p_py)), "scored": int(scored.sum()), "eligible": int(eligible.sum()),
        "scored_equals_eligible": bool(np.array_equal(scored, eligible)),
        "max_abs_dp": float(diff.max()) if len(diff) else 0.0,
        "n_dp_above_tol": int((diff > tol).sum()), "tol": tol,
        "threshold": thr,
        "above_cpp": int((p_cpp[scored] >= thr).sum()), "above_py": int((p_py[scored] >= thr).sum()),
        "decision_disagreements": int(((p_cpp[scored] >= thr) != (p_py[scored] >= thr)).sum()),
        "dump_model": meta.get("ml_branch_stopper_model"), "dump_model_summary": meta.get("ml_branch_stopper_summary"),
    }
    res["ok"] = res["scored_equals_eligible"] and res["n_dp_above_tol"] == 0
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_json")
    ap.add_argument("labels_h5")
    ap.add_argument("dump_root")
    ap.add_argument("--threshold", type=float, default=None, help="default: the one in the dump meta")
    ap.add_argument("--tol", type=float, default=1e-5)
    args = ap.parse_args(argv)
    res = compare(args.model_json, args.labels_h5, args.dump_root, args.threshold, args.tol)
    print(json.dumps(res, indent=1))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
