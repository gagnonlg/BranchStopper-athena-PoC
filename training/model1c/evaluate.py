"""Offline evaluation: per-row classification metrics and a stopping simulation.

The simulation replays the frozen rule "p_safe >= threshold => stop" on the dumped
(OFF) trees: the first eligible state on a branch with p >= threshold stops it, and
everything below it is never explored. It reports
  * states_saved: stopper calls (CKF states) below the stop points that would not run;
  * selected_lost: final selected tracks whose branch was cut.
This ignores feedback (seed dedup, brem reruns): it is a proxy, not a measurement.
"""

from __future__ import annotations

import numpy as np
import torch

from .data import Paths, Split

THRESHOLDS = (0.5, 0.9, 0.95, 0.99, 0.995, 0.999)


def predict_rows(trainer, model, loader, n_rows: int) -> np.ndarray:
    out = np.full(n_rows, np.nan, dtype=np.float64)
    for rows, p in trainer.predict(model, dataloaders=loader):
        out[rows.numpy()] = p.double().numpy()
    if np.isnan(out).any():
        raise RuntimeError("some rows did not receive a prediction")
    return out


def bce(p: np.ndarray, y: np.ndarray) -> float:
    pt = torch.from_numpy(np.clip(p, 1e-12, 1 - 1e-12))
    return float(torch.nn.functional.binary_cross_entropy(pt, torch.from_numpy(y.astype(np.float64))))


def auroc(p: np.ndarray, y: np.ndarray) -> float:
    from torchmetrics.functional.classification import binary_auroc
    if y.min() == y.max():
        return float("nan")
    return float(binary_auroc(torch.from_numpy(p), torch.from_numpy(y.astype(np.int64))))


def simulate_stopping(split: Split, p: np.ndarray, threshold: float,
                      paths: Paths | None = None) -> dict:
    paths = paths or Paths.build(split.parent)
    want = split.eligible & (p >= threshold)
    killed = np.zeros(len(split), dtype=bool)          # an ancestor already stopped
    order = np.argsort(paths.depth, kind="stable")
    bounds = np.flatnonzero(np.diff(paths.depth[order])) + 1
    for grp in np.split(order, bounds):
        nr = grp[split.parent[grp] >= 0]
        par = split.parent[nr]
        killed[nr] = killed[par] | want[par]
    stop = want & ~killed
    roots = split.parent < 0
    total_sel = int(split.n_desc_selected[roots].sum())
    saved = int(split.n_desc_states[stop].sum())
    lost = int(split.n_desc_selected[stop].sum())
    return {
        "threshold": threshold,
        "n_stops": int(stop.sum()),
        "states_total": len(split),
        "states_saved": saved,
        "states_saved_frac": saved / max(len(split), 1),
        "selected_total": total_sel,
        "selected_lost": lost,
        "selected_lost_frac": lost / max(total_sel, 1),
    }


def evaluate_split(split: Split, p: np.ndarray, thresholds=THRESHOLDS) -> dict:
    t = split.target
    y = split.label[t].astype(np.int64)
    pt = p[t]
    res = {"n_targets": int(t.sum()), "positive_frac": float(y.mean()),
           "loss": bce(pt, y), "auroc": auroc(pt, y), "per_threshold": []}
    paths = Paths.build(split.parent)
    for thr in thresholds:
        sel = pt >= thr
        row = {
            "row_tpr": float(sel[y == 1].mean()) if (y == 1).any() else float("nan"),
            "row_fpr": float(sel[y == 0].mean()) if (y == 0).any() else float("nan"),
        }
        row.update(simulate_stopping(split, p, thr, paths))
        res["per_threshold"].append(row)
    return res
