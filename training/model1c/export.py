"""Export a trained Model 1C run to one self-contained JSON file for athena inference.

The file holds everything the C++ side needs, and nothing it has to infer:

* ``model``: GRU + logistic head weights, PyTorch layout, row-major flat lists,
  float32 values (each written as the exact decimal of the float32);
* ``preprocessing``: per-feature clip/standardize parameters (binary passthrough);
* ``features``: the input order (names as in the label-builder HDF5);
* ``reference``: raw-feature sequences with the PyTorch outputs, used as parity
  tests by the C++ implementation;
* ``provenance``: digests of the run files and the training configuration.

Inference recipe (per state, in CKF order, h_0 = 0 for each seed root;
a child state starts from its parent's hidden state):

    x_j = x_raw_j                                       if binary_j
        = float32((clip(x_raw_j, min_j, max_j) - mean_j) / std_j)   otherwise (float64 math)
    r = sigmoid(W_ir x + b_ir + W_hr h + b_hr)
    z = sigmoid(W_iz x + b_iz + W_hz h + b_hz)
    n = tanh(W_in x + b_in + r * (W_hn h + b_hn))
    h' = (1 - z) * n + z * h
    p_safe = sigmoid(head_w . h' + head_b)

Gate blocks in weight_ih / weight_hh / bias_* are ordered r, z, n (PyTorch).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .data import Paths, Preprocessor, _decode
from .net import GRUStopper

FORMAT = "athena-branch-stopper-gru"
FORMAT_VERSION = 1
EXPORTER_VERSION = "1.0"


# --------------------------------------------------------------------------- reference math

def preprocess(x_raw: np.ndarray, prep: Preprocessor) -> np.ndarray:
    """Exactly Preprocessor.transform_ (float64 math, float32 result), on a copy."""
    x = np.array(x_raw, dtype=np.float32, copy=True)
    prep.transform_(x)
    return x


def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def gru_reference(x: np.ndarray, w: dict, h0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Step-by-step float64 GRU over preprocessed x [T, F]; returns (logits [T], h [T, H]).

    Written the way the C++ code will be (one step at a time, explicit gates), as an
    independent check of the exported layout against torch.nn.GRU.
    """
    H = w["hidden_size"]
    wih = np.asarray(w["weight_ih"], np.float64).reshape(3 * H, w["input_size"])
    whh = np.asarray(w["weight_hh"], np.float64).reshape(3 * H, H)
    bih = np.asarray(w["bias_ih"], np.float64)
    bhh = np.asarray(w["bias_hh"], np.float64)
    hw = np.asarray(w["head_weight"], np.float64)
    hb = float(w["head_bias"])
    h = np.zeros(H) if h0 is None else np.asarray(h0, np.float64)
    logits, hs = [], []
    for xt in np.asarray(x, np.float64):
        gi = wih @ xt + bih
        gh = whh @ h + bhh
        r = _sigmoid(gi[:H] + gh[:H])
        z = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        h = (1.0 - z) * n + z * h
        hs.append(h.copy())
        logits.append(hw @ h + hb)
    return np.asarray(logits), np.asarray(hs).reshape(-1, H)


def torch_logits(net: GRUStopper, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return net(torch.from_numpy(np.asarray(x, np.float32))[None]).squeeze(0).double().numpy()


# --------------------------------------------------------------------------- reference sequences

def synthetic_sequences(prep: Preprocessor, n: int, length: int, seed: int) -> list[np.ndarray]:
    """Raw-feature sequences that cover the input range, 25% beyond [min, max] to exercise clipping."""
    rng = np.random.default_rng(seed)
    lo, hi = prep.minimum, prep.maximum
    span = np.where(hi > lo, hi - lo, 1.0)
    out = []
    for _ in range(n):
        x = rng.uniform(lo - 0.25 * span, hi + 0.25 * span, size=(length, len(lo)))
        for j, b in enumerate(prep.binary):
            if b:
                x[:, j] = rng.integers(0, 2, size=length)
        out.append(x.astype(np.float32))
    return out


def h5_sequences(path: str | Path, features: Sequence[str], n: int, seed: int
                 ) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    """n root->leaf paths from a label-builder file: (raw x per path, keys per path, file info).

    The longest path is always included; the rest are a seeded random choice.
    """
    import h5py
    with h5py.File(path, "r") as f:
        names = _decode(f["feature_names"][:])
        missing = [nm for nm in features if nm not in names]
        if missing:
            raise ValueError(f"{path}: features not in file: {missing}")
        cols = [names.index(nm) for nm in features]
        parent = f["parent_row"][:].astype(np.int64)
        paths = Paths.build(parent)
        leaves = paths.leaves
        rng = np.random.default_rng(seed)
        longest = leaves[np.argmax(paths.depth[leaves])]
        others = leaves[leaves != longest]
        pick = np.concatenate([[longest], rng.choice(others, size=min(n - 1, len(others)), replace=False)])
        idx = paths.index_matrix(np.sort(pick))
        rows = np.unique(idx[idx >= 0])
        feats = f["features"][rows][:, cols]
        k = f["keys"]
        keys = np.stack([k[c][:][rows] for c in ("run", "event", "seed_type", "seed_index", "state_index")], 1)
        info = {"file": str(path), "builder_version": str(f.attrs.get("builder_version", "")),
                "meta": json.loads(f.attrs["meta"]) if "meta" in f.attrs else {}}
    pos = {r: i for i, r in enumerate(rows.tolist())}
    xs, ks = [], []
    for row in idx:
        sel = [pos[r] for r in row.tolist() if r >= 0]
        xs.append(np.asarray(feats[sel], np.float32))
        ks.append(keys[sel].astype(np.int64))
    return xs, ks, info


# --------------------------------------------------------------------------- export

def _f32_list(a) -> list[float]:
    # float(np.float32) -> the exact float64 value of the float32; repr round-trips it,
    # so strtof/strtod of the written decimal gives back the identical float32.
    return [float(v) for v in np.asarray(a, dtype=np.float32).ravel()]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_run(run_dir: str | Path) -> tuple[GRUStopper, Preprocessor, dict, list[str]]:
    run = Path(run_dir)
    blob = torch.load(run / "model1c_best.pt", map_location="cpu", weights_only=False)
    features = list(blob["features"])
    prep = Preprocessor.from_json(json.loads((run / "preprocessing.json").read_text()))
    if prep.features != features:
        raise ValueError("model1c_best.pt and preprocessing.json disagree on the feature list")
    net = GRUStopper(len(features), int(blob["hidden_size"]))
    net.load_state_dict(blob["state_dict"])
    net.eval()
    return net, prep, blob, features


def weights_dict(net: GRUStopper) -> dict:
    g = net.gru
    if g.num_layers != 1 or g.bidirectional or not g.bias:
        raise ValueError("only a 1-layer unidirectional GRU with biases is supported")
    return {
        "kind": "gru", "input_size": g.input_size, "hidden_size": g.hidden_size,
        "gate_order": ["r", "z", "n"], "layout": "row-major [3*hidden, input] / [3*hidden, hidden]",
        "weight_ih": _f32_list(g.weight_ih_l0.detach()), "weight_hh": _f32_list(g.weight_hh_l0.detach()),
        "bias_ih": _f32_list(g.bias_ih_l0.detach()), "bias_hh": _f32_list(g.bias_hh_l0.detach()),
        "head_weight": _f32_list(net.head.weight.detach()),
        "head_bias": _f32_list(net.head.bias.detach())[0],
    }


def _reference_entry(name: str, x_raw: np.ndarray, net: GRUStopper, prep: Preprocessor,
                     w: dict, keys: np.ndarray | None, tol: float) -> dict:
    x = preprocess(x_raw, prep)
    lt = torch_logits(net, x)
    lr, _ = gru_reference(x, w)
    worst = float(np.max(np.abs(lt - lr))) if len(lt) else 0.0
    if not worst <= tol:
        raise RuntimeError(f"reference {name}: numpy GRU differs from torch by {worst:g} (> {tol:g})")
    e = {"name": name, "length": int(len(x_raw)), "x_raw": [_f32_list(r) for r in x_raw],
         "x_preprocessed": [_f32_list(r) for r in x],
         "logit": [float(v) for v in lt], "p_safe": [float(v) for v in 1.0 / (1.0 + np.exp(-lt))]}
    if keys is not None:
        e["keys"] = {"columns": ["run", "event", "seed_type", "seed_index", "state_index"],
                     "rows": keys.tolist()}
    return e


def export_run(run_dir: str | Path, h5: str | Path | None = None, n_synthetic: int = 4,
               synthetic_length: int = 24, n_h5_paths: int = 8, seed: int = 20261118,
               tol: float = 1e-5) -> dict:
    run = Path(run_dir)
    net, prep, blob, features = load_run(run)
    w = weights_dict(net)

    refs = [_reference_entry(f"synthetic_{i}", x, net, prep, w, None, tol)
            for i, x in enumerate(synthetic_sequences(prep, n_synthetic, synthetic_length, seed))]
    h5_info = None
    if h5 is not None:
        xs, ks, h5_info = h5_sequences(h5, features, n_h5_paths, seed)
        refs += [_reference_entry(f"h5_path_{i}", x, net, prep, w, k, tol) for i, (x, k) in enumerate(zip(xs, ks))]

    prov = {"run_dir": str(run.resolve()), "exporter_version": EXPORTER_VERSION,
            "exported_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "torch_version": torch.__version__,
            "sha256": {n: sha256(run / n) for n in ("model1c_best.pt", "preprocessing.json")}}
    for name in ("run_config.json", "metrics.json", "fit_state.json"):
        if (run / name).is_file():
            prov["sha256"][name] = sha256(run / name)
    if (run / "run_config.json").is_file():
        prov["train_args"] = json.loads((run / "run_config.json").read_text()).get("args", {})
    if (run / "metrics.json").is_file():
        m = json.loads((run / "metrics.json").read_text())
        prov["metrics"] = {k: m[k] for k in ("stop_reason", "training_complete", "best_val_loss") if k in m}
        ev = m.get("eval", {})
        prov["metrics"]["auroc"] = {s: ev[s].get("auroc") for s in ev if isinstance(ev[s], dict)}
    if h5_info is not None:
        prov["reference_h5"] = h5_info

    return {
        "format": FORMAT, "format_version": FORMAT_VERSION,
        "features": features,
        "preprocessing": {
            "binary": [bool(b) for b in prep.binary],
            "minimum": prep.minimum.tolist(), "maximum": prep.maximum.tolist(),
            "mean": prep.mean.tolist(), "std": prep.std.tolist(),
            "recipe": "binary: x; else float32((clip(x, minimum, maximum) - mean) / std), float64 math",
        },
        "model": w,
        "output": {"name": "p_safe", "meaning": "probability that stopping this branch here loses no selected track",
                   "activation": "sigmoid(head_weight . h + head_bias)", "h0": "zeros per seed root",
                   "inheritance": "a child state starts from its parent's hidden state"},
        "reference": {"tolerance_logit_numpy_vs_torch": tol, "sequences": refs},
        "provenance": prov,
    }


def write_export(doc: dict, out: str | Path) -> None:
    Path(out).write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")


def load_export(path: str | Path) -> dict:
    doc = json.loads(Path(path).read_text())
    if doc.get("format") != FORMAT or doc.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: not a {FORMAT} v{FORMAT_VERSION} file")
    return doc
