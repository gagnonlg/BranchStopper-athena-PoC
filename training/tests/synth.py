"""Synthetic label-builder-style HDF5 files (same layout as branch_labels.h5)."""

from __future__ import annotations

import json

import h5py
import numpy as np

FEATURES = ["n_track_states", "n_meas", "chi2", "is_hole", "is_measurement", "filt_qop", "const"]


def make_forest(rng, n_seeds: int, fork_prob: float, max_depth: int = 12):
    """Returns parent, depth, seed_of (rows in creation order, children after parents)."""
    parent, depth, seed_of = [], [], []
    for s in range(n_seeds):
        frontier = [(-1, 0)]
        while frontier:
            par, d = frontier.pop(0)
            row = len(parent)
            parent.append(par)
            depth.append(d)
            seed_of.append(s)
            if d + 1 >= max_depth or (d > 2 and rng.random() < 0.15):
                continue
            n_child = 2 if rng.random() < fork_prob else 1
            frontier += [(row, d + 1)] * n_child
    return np.array(parent), np.array(depth), np.array(seed_of)


def write_h5(path, events, run=1, n_seeds=20, fork_prob=0.0, seed=0, cutoff=1):
    rng = np.random.default_rng(seed)
    blocks = []
    offset = 0
    for ev in events:
        par, dep, sd = make_forest(rng, n_seeds, fork_prob)
        n = len(par)
        blocks.append((np.where(par >= 0, par + offset, -1), dep, sd, np.full(n, ev)))
        offset += n
    parent = np.concatenate([b[0] for b in blocks])
    depth = np.concatenate([b[1] for b in blocks])
    seed_idx = np.concatenate([b[2] for b in blocks])
    event = np.concatenate([b[3] for b in blocks])
    n = len(parent)
    has_child = np.zeros(n, bool)
    has_child[parent[parent >= 0]] = True
    leaf = ~has_child
    # leaves: some stopped (non-eligible), some selected
    stopped = leaf & (rng.random(n) < 0.3)
    self_sel = leaf & ~stopped & (rng.random(n) < 0.5)
    n_desc_sel = self_sel.astype(np.int64)
    n_desc_states = np.zeros(n, np.int64)
    for r in range(n - 1, -1, -1):
        p = parent[r]
        if p >= 0:
            n_desc_sel[p] += n_desc_sel[r]
            n_desc_states[p] += n_desc_states[r] + 1
    eligible = ~stopped
    y_desc = (n_desc_sel == 0).astype(np.int8)
    y_corbin = np.where(rng.random(n) < 0.2, -1, y_desc).astype(np.int8)
    qop = rng.normal(0, 1, n)
    x = np.stack([depth + 1, depth // 2 + 1, rng.exponential(1, n) + 4 * y_desc,
                  rng.random(n) < 0.2, rng.random(n) < 0.7, qop, np.full(n, 4.0)], 1).astype(np.float32)
    with h5py.File(path, "w") as f:
        f["features"] = x
        f["feature_names"] = np.array(FEATURES, dtype="S")
        f["categorical_features"] = np.array([], dtype="S")
        f["parent_row"] = parent.astype(np.int64)
        k = f.create_group("keys")
        k["run"] = np.full(n, run, np.uint64)
        k["event"] = event.astype(np.uint64)
        k["seed_type"] = np.zeros(n, np.int32)
        k["seed_index"] = seed_idx.astype(np.int32)
        k["state_index"] = np.arange(n, dtype=np.int32)
        k["measurement_index"] = np.zeros(n, np.int32)
        lab = f.create_group("labels")
        lab["depth"] = depth.astype(np.int32)
        lab["eligible"] = eligible.astype(np.int8)
        lab["y_desc"] = y_desc
        lab["y_corbin_dk"] = y_corbin
        lab["y_corbin_d"] = y_corbin
        lab["n_desc_states"] = n_desc_states.astype(np.int32)
        lab["n_desc_selected"] = n_desc_sel.astype(np.int32)
        f.attrs["meta"] = json.dumps({"num_measurements_cut_off": [cutoff]})
    return path
