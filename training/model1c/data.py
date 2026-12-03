"""Data loading, preprocessing and history (path) batching for Model 1C.

Input: HDF5 files written by /workspace/label-builder (one row per first-pass
branchStopper call, `parent_row` links each state to its parent).

Training formulation
--------------------
Corbin's Model 1C scores a state from the GRU state after reading the full
root -> state history. A GRU is causal, so running it once over a whole
root -> leaf path gives the exact per-target output at every step of that path.
We therefore batch *paths* instead of single-target sequences:

* every row is "owned" by exactly one path (the path reached by following the
  first child at every fork, i.e. a deterministic path decomposition of the tree);
* a path's loss mask selects the target rows it owns, so every target row counts
  exactly once per epoch, and the GRU input for it is exactly its own ancestor
  chain. This is mathematically identical to Corbin's per-target batches.

With numMeasurementsCutOff = 1 every seed is a chain, so there is one path per seed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

# ITk equivalents of Corbin's 56 base features (contracts.BASE_FEATURES).
# Dropped: too_many_holes/too_many_outliers (replaced by holes_left/outliers_left),
# delta_phi_raw (= delta_phi here), source_link_* (index/geometry-id are arbitrary;
# has_source_link = is_measurement | is_outlier; volume/layer/sensitive = geo_*).
CORBIN_FEATURES: tuple[str, ...] = (
    "n_track_states", "n_meas", "n_holes", "n_outliers", "chi2", "ndf", "chi2_ndf",
    "state_chi2", "path_length", "calibrated_size", "geo_volume", "geo_layer",
    "geo_sensitive", "is_measurement", "is_hole", "is_outlier", "has_material",
    "enough_measurements", "holes_left", "outliers_left",
    "chi2ndf_gt_1p5", "chi2ndf_gt_2p0", "chi2ndf_gt_3p0", "chi2ndf_gt_5p0",
    "pred_cov_trace", "filt_cov_trace", "cov_trace_delta",
    "pred_loc0", "pred_loc1", "filt_loc0", "filt_loc1", "delta_loc0", "delta_loc1",
    "pred_qop", "filt_qop", "delta_qop", "pred_theta", "filt_theta", "delta_theta",
    "pred_phi", "filt_phi", "delta_phi", "delta_phi_circular",
    "abs_eta", "sin_phi", "cos_phi", "abs_cos_incidence",
    "filtered_delta_norm2", "pred_bound_norm2", "filt_bound_norm2",
)

LABELS = ("y_desc", "y_corbin_dk", "y_corbin_d")


def is_binary_feature(name: str) -> bool:
    """Corbin's rule (is_/has_/enough_/too_many_/chi2ndf_gt_) plus ITk 0/1 flags."""
    return name.startswith(("is_", "has_", "enough_", "too_many_", "chi2ndf_gt_")) or name in (
        "no_expected_hit", "det_is_pixel")


def _decode(arr) -> list[str]:
    return [x.decode() if isinstance(x, bytes) else str(x) for x in arr]


def feature_names_in(path: Path) -> list[str]:
    with h5py.File(path, "r") as f:
        return _decode(f["feature_names"][:])


def resolve_features(spec: str, available: Sequence[str]) -> list[str]:
    """`corbin`, `all`, or a path to a text file with one feature name per line."""
    if spec == "corbin":
        names = list(CORBIN_FEATURES)
    elif spec == "all":
        names = list(available)
    else:
        names = [ln.split("#")[0].strip() for ln in Path(spec).read_text().splitlines()]
        names = [n for n in names if n]
    missing = [n for n in names if n not in available]
    if missing:
        raise ValueError(f"features not in the dataset: {missing}")
    if len(set(names)) != len(names):
        raise ValueError("duplicate feature names")
    return names


def _hash_keep(keys: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Deterministic per-row sampling from the row keys (splitmix64 hash)."""
    if fraction >= 1.0:
        return np.ones(len(keys), dtype=bool)
    with np.errstate(over="ignore"):
        x = np.full(len(keys), np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15), dtype=np.uint64)
        for col in keys.T:
            x ^= col.astype(np.uint64)
            x += np.uint64(0x9E3779B97F4A7C15)
            x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53) < fraction


@dataclass
class Split:
    """All rows of one split (one or several h5 files concatenated)."""

    name: str
    files: list[str]
    x: np.ndarray            # [N, F] float32 (raw, then preprocessed in place)
    parent: np.ndarray       # [N] int64, global row index, -1 = root
    depth: np.ndarray        # [N] int32
    eligible: np.ndarray     # [N] bool
    label: np.ndarray        # [N] int8, -1 = excluded
    n_desc_states: np.ndarray
    n_desc_selected: np.ndarray
    keys: np.ndarray         # [N, 5] int64: run, event, seed_type, seed_index, state_index
    meta: list[dict] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.parent)

    @property
    def target(self) -> np.ndarray:
        """Rows with a defined training label."""
        return self.eligible & (self.label >= 0)

    def events(self) -> set[tuple[int, int]]:
        return set(map(tuple, np.unique(self.keys[:, :2], axis=0).tolist()))


def load_split(name: str, paths: Sequence[str | Path], features: Sequence[str],
               label: str, chunk_rows: int = 1 << 18) -> Split:
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    parts = []
    offset = 0
    metas = []
    for path in paths:
        with h5py.File(path, "r") as f:
            names = _decode(f["feature_names"][:])
            cols = np.array([names.index(n) for n in features])
            n = f["features"].shape[0]
            x = np.empty((n, len(cols)), dtype=np.float32)
            for start in range(0, n, chunk_rows):
                x[start:start + chunk_rows] = f["features"][start:start + chunk_rows][:, cols]
            parent = f["parent_row"][:].astype(np.int64)
            if np.any(parent >= np.arange(n)) or np.any(parent < -1):
                raise ValueError(f"{path}: parent_row must be -1 or an earlier row")
            parent = np.where(parent >= 0, parent + offset, -1)
            k = f["keys"]
            keys = np.stack([k["run"][:].astype(np.int64), k["event"][:].astype(np.int64),
                             k["seed_type"][:].astype(np.int64), k["seed_index"][:].astype(np.int64),
                             k["state_index"][:].astype(np.int64)], axis=1)
            lab = f["labels"]
            parts.append(dict(
                x=x, parent=parent, depth=lab["depth"][:].astype(np.int32),
                eligible=lab["eligible"][:].astype(bool), label=lab[label][:].astype(np.int8),
                n_desc_states=lab["n_desc_states"][:].astype(np.int64),
                n_desc_selected=lab["n_desc_selected"][:].astype(np.int64), keys=keys))
            metas.append(json.loads(f.attrs["meta"]) if "meta" in f.attrs else {})
        offset += n
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if not np.isfinite(cat["x"]).all():
        raise ValueError(f"{name}: non-finite feature values")
    return Split(name=name, files=[str(p) for p in paths], meta=metas, **cat)


def check_splits(splits: Sequence[Split], allow_overlap: bool = False) -> None:
    """(run, event) must be disjoint across all input files; configs must agree."""
    if not allow_overlap:
        seen: dict[tuple[int, int], str] = {}
        for s in splits:
            for ev in s.events():
                if ev in seen and seen[ev] != s.name:
                    raise ValueError(f"(run, event) {ev} is in both {seen[ev]} and {s.name}")
                seen[ev] = s.name
    cut = {json.dumps(m.get("num_measurements_cut_off")) for s in splits for m in s.meta}
    if len(cut) > 1:
        raise ValueError(f"inputs mix numMeasurementsCutOff values: {sorted(cut)}")


def check_train_files_disjoint(paths: Sequence[str | Path]) -> None:
    seen: dict[tuple[int, int], str] = {}
    for p in paths:
        with h5py.File(p, "r") as f:
            ev = np.unique(np.stack([f["keys/run"][:].astype(np.int64),
                                     f["keys/event"][:].astype(np.int64)], 1), axis=0)
        for e in map(tuple, ev.tolist()):
            if e in seen:
                raise ValueError(f"(run, event) {e} is in both {seen[e]} and {p}")
            seen[e] = str(p)


# --------------------------------------------------------------------------- preprocessing

@dataclass
class Preprocessor:
    """Corbin's recipe: clip to TRAIN min/max, standardize with TRAIN stats; binary as-is."""

    features: list[str]
    binary: list[bool]
    minimum: np.ndarray
    maximum: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, rows: np.ndarray, features: Sequence[str],
            chunk: int = 1 << 18) -> "Preprocessor":
        idx = np.flatnonzero(rows)
        if len(idx) == 0:
            raise ValueError("no TRAIN rows to fit the preprocessing on")
        f = x.shape[1]
        mn, mx = np.full(f, np.inf), np.full(f, -np.inf)
        s1, n = np.zeros(f), 0
        for a in range(0, len(idx), chunk):
            v = x[idx[a:a + chunk]].astype(np.float64)
            mn, mx = np.minimum(mn, v.min(0)), np.maximum(mx, v.max(0))
            s1 += v.sum(0)
            n += len(v)
        mean = s1 / n
        s2 = np.zeros(f)
        for a in range(0, len(idx), chunk):
            v = np.clip(x[idx[a:a + chunk]].astype(np.float64), mn, mx) - mean
            s2 += (v * v).sum(0)
        std = np.sqrt(s2 / n)
        std = np.where(std > 0, std, 1.0)                 # zero-variance policy: std = 1
        binary = [is_binary_feature(nm) for nm in features]
        for j, b in enumerate(binary):
            if b:
                vals = np.unique(x[idx, j])
                if not np.isin(vals, (0.0, 1.0)).all():
                    raise ValueError(f"binary feature {features[j]} has values {vals[:10]}")
        return cls(list(features), binary, mn, mx, mean, std)

    def transform_(self, x: np.ndarray, chunk: int = 1 << 18) -> None:
        cont = ~np.asarray(self.binary)
        lo, hi = self.minimum[cont], self.maximum[cont]
        mu, sd = self.mean[cont], self.std[cont]
        for a in range(0, len(x), chunk):
            v = x[a:a + chunk, cont].astype(np.float64)
            x[a:a + chunk, cont] = ((np.clip(v, lo, hi) - mu) / sd).astype(np.float32)

    def to_json(self) -> dict:
        return {
            "features": self.features, "binary": self.binary,
            "minimum": self.minimum.tolist(), "maximum": self.maximum.tolist(),
            "mean": self.mean.tolist(), "std": self.std.tolist(),
            "zero_variance_policy": "std=1", "out_of_range_policy": "clip_to_train_min_max",
            "binary_policy": "passthrough",
        }

    @classmethod
    def from_json(cls, d: dict) -> "Preprocessor":
        return cls(d["features"], d["binary"], *(np.asarray(d[k], dtype=np.float64)
                                                for k in ("minimum", "maximum", "mean", "std")))


# --------------------------------------------------------------------------- paths

@dataclass
class Paths:
    """Path decomposition of a forest given by `parent` (children after parents)."""

    parent: np.ndarray
    depth: np.ndarray        # recomputed from parent (root = 0)
    owner: np.ndarray        # [N] leaf row whose path owns this row
    leaves: np.ndarray       # [P] leaf rows (one per path)

    @classmethod
    def build(cls, parent: np.ndarray) -> "Paths":
        n = len(parent)
        rows = np.arange(n)
        nonroot = parent >= 0
        depth = np.zeros(n, dtype=np.int64)
        # parents precede children, so one forward sweep per depth level suffices;
        # vectorize by repeatedly resolving until stable (max depth iterations)
        todo = np.flatnonzero(nonroot)
        while len(todo):
            p = parent[todo]
            ready = ~nonroot[p] | (depth[p] > 0)
            depth[todo[ready]] = depth[p[ready]] + 1
            todo = todo[~ready]
        first_child = np.full(n, n, dtype=np.int64)
        np.minimum.at(first_child, parent[nonroot], rows[nonroot])
        is_leaf = first_child == n
        owner = rows.copy()
        order = np.argsort(-depth, kind="stable")            # deepest first
        d_sorted = depth[order]
        bounds = np.flatnonzero(np.diff(d_sorted)) + 1
        for grp in np.split(order, bounds):
            inner = grp[~is_leaf[grp]]
            owner[inner] = owner[first_child[inner]]
        return cls(parent=parent, depth=depth, owner=owner, leaves=np.flatnonzero(is_leaf))

    def index_matrix(self, leaves: np.ndarray) -> np.ndarray:
        """[B, T] global row indices root -> leaf, left aligned, -1 padded."""
        lengths = self.depth[leaves] + 1
        out = np.full((len(leaves), int(lengths.max())), -1, dtype=np.int64)
        b = np.arange(len(leaves))
        cur = leaves.copy()
        while True:
            alive = cur >= 0
            if not alive.any():
                break
            out[b[alive], self.depth[cur[alive]]] = cur[alive]
            cur[alive] = self.parent[cur[alive]]
        return out


class PathBatcher:
    """Builds padded batches of root -> leaf paths with per-step loss masks."""

    def __init__(self, split: Split, target_mask: np.ndarray, only_with_targets: bool = True):
        self.split = split
        self.paths = Paths.build(split.parent)
        self.target_mask = target_mask
        leaves = self.paths.leaves
        if only_with_targets:
            n_t = np.bincount(self.paths.owner[target_mask], minlength=len(split))
            leaves = leaves[n_t[leaves] > 0]
        self.leaves = leaves

    def __len__(self) -> int:
        return len(self.leaves)

    def n_targets(self) -> int:
        return int(self.target_mask.sum())

    def batch(self, leaves: np.ndarray) -> dict[str, np.ndarray]:
        idx = self.paths.index_matrix(np.asarray(leaves, dtype=np.int64))
        valid = idx >= 0
        safe = np.where(valid, idx, 0)
        x = self.split.x[safe]
        x[~valid] = 0.0
        owned = valid & (self.paths.owner[safe] == np.asarray(leaves)[:, None])
        return {
            "x": x,
            "y": np.where(valid, self.split.label[safe], 0).astype(np.float32),
            "loss_mask": owned & self.target_mask[safe],
            "owned_mask": owned,
            "rows": np.where(owned, idx, -1),
        }


def target_mask_for(split: Split, fraction: float = 1.0, seed: int = 123) -> np.ndarray:
    return split.target & _hash_keep(split.keys, fraction, seed)


def file_digest(path: str | Path, nbytes: int = 1 << 20) -> str:
    """Cheap provenance: sha256 of size + first/last MiB."""
    p = Path(path)
    h = hashlib.sha256(str(p.stat().st_size).encode())
    with open(p, "rb") as f:
        h.update(f.read(nbytes))
        f.seek(max(0, p.stat().st_size - nbytes))
        h.update(f.read(nbytes))
    return h.hexdigest()
