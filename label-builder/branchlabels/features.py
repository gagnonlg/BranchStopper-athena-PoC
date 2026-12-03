"""Per-state feature matrix.

Raw dump columns are used as-is. The derived columns re-create Corbin's 56 (those that have an
ITk equivalent) plus ITk-specific ones. His C++ feature code is not available, so the definitions
of the derived ones below are ours:

  n_track_states      depth + 1 (states on the branch so far, this one included)
  chi2_ndf            chi2 / max(ndf, 1)
  enough_measurements n_meas >= cut_min_meas
  *_left              cut - count (remaining budget before the existing stopper fires);
                      UNLIMITED when the cut is off (-1)
  chi2ndf_gt_X        chi2_ndf > X
  *_cov_trace         sum of the 5 bound-parameter covariance diagonals
  cov_trace_delta     filtered_cov_trace - predicted_cov_trace
  delta_*             filtered - predicted (delta_phi_circular wrapped to (-pi, pi])
  abs_eta, sin_phi, cos_phi from the filtered theta / phi
  filtered_delta_norm2  sum_i (filt_i - pred_i)^2 / pred_cov_i   (pull-like, dimensionless)
  *_bound_norm2       sum of the squared bound parameters
  r                   sqrt(x^2 + y^2)
  filt_pt             |sin(theta) / qop| (GeV, assuming qop in 1/GeV)
  seed_*              from the seeds tree (initial parameters, number of seed measurements)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .reader import Dump
from .labels import Structure

UNLIMITED = 99.0

RAW = [
    "n_meas", "n_holes", "n_outliers", "chi2", "ndf",
    "n_pix_hits", "n_strip_hits", "n_pix_holes", "n_strip_holes", "n_pix_outliers", "n_strip_outliers",
    "is_measurement", "is_outlier", "is_hole", "no_expected_hit", "has_material", "is_sensitive",
    "meas_type", "state_chi2", "path_length", "calibrated_size",
    "geo_volume", "geo_layer", "geo_sensitive",
    "det_is_pixel", "det_barrel_ec", "det_layer_disk", "det_eta_module", "det_phi_module",
    "x", "y", "z", "abs_cos_incidence",
    "pred_loc0", "pred_loc1", "pred_phi", "pred_theta", "pred_qop",
    "pred_cov_loc0", "pred_cov_loc1", "pred_cov_phi", "pred_cov_theta", "pred_cov_qop",
    "filt_loc0", "filt_loc1", "filt_phi", "filt_theta", "filt_qop",
    "filt_cov_loc0", "filt_cov_loc1", "filt_cov_phi", "filt_cov_theta", "filt_cov_qop",
    "cut_min_meas", "cut_max_holes", "cut_max_outliers", "cut_max_holes_outliers", "cut_pt_min",
]

# integer IDs / codes; a model should embed or one-hot these, not treat them as magnitudes
CATEGORICAL = [
    "meas_type", "geo_volume", "geo_layer", "geo_sensitive",
    "det_is_pixel", "det_barrel_ec", "det_layer_disk", "det_eta_module", "det_phi_module", "seed_type",
]

PARAMS = ["loc0", "loc1", "phi", "theta", "qop"]


def _left(cut: np.ndarray, count: np.ndarray) -> np.ndarray:
    return np.where(cut < 0, UNLIMITED, cut - count).astype(np.float64)


def build_features(dump: Dump, s: Structure) -> pd.DataFrame:
    st = dump.states
    f = pd.DataFrame({c: st[c].to_numpy().astype(np.float64) for c in RAW})

    f["n_track_states"] = s.depth + 1.0
    f["chi2_ndf"] = f["chi2"] / np.maximum(f["ndf"], 1.0)
    f["enough_measurements"] = (f["n_meas"] >= f["cut_min_meas"]).astype(np.float64)
    f["holes_left"] = _left(st["cut_max_holes"].to_numpy(), st["n_holes"].to_numpy())
    f["outliers_left"] = _left(st["cut_max_outliers"].to_numpy(), st["n_outliers"].to_numpy())
    f["holes_outliers_left"] = _left(st["cut_max_holes_outliers"].to_numpy(),
                                     st["n_holes"].to_numpy() + st["n_outliers"].to_numpy())
    f["meas_missing"] = np.maximum(f["cut_min_meas"] - f["n_meas"], 0.0)
    for thr, name in [(1.5, "1p5"), (2.0, "2p0"), (3.0, "3p0"), (5.0, "5p0")]:
        f[f"chi2ndf_gt_{name}"] = (f["chi2_ndf"] > thr).astype(np.float64)

    pred = np.stack([f[f"pred_{p}"] for p in PARAMS], axis=1)
    filt = np.stack([f[f"filt_{p}"] for p in PARAMS], axis=1)
    pcov = np.stack([f[f"pred_cov_{p}"] for p in PARAMS], axis=1)
    fcov = np.stack([f[f"filt_cov_{p}"] for p in PARAMS], axis=1)
    f["pred_cov_trace"] = pcov.sum(axis=1)
    f["filt_cov_trace"] = fcov.sum(axis=1)
    f["cov_trace_delta"] = f["filt_cov_trace"] - f["pred_cov_trace"]
    for i, p in enumerate(PARAMS):
        f[f"delta_{p}"] = filt[:, i] - pred[:, i]
    f["delta_phi_circular"] = np.angle(np.exp(1j * f["delta_phi"].to_numpy()))
    f["filtered_delta_norm2"] = (((filt - pred) ** 2) / np.where(pcov > 0, pcov, np.inf)).sum(axis=1)
    f["pred_bound_norm2"] = (pred ** 2).sum(axis=1)
    f["filt_bound_norm2"] = (filt ** 2).sum(axis=1)

    theta = f["filt_theta"].to_numpy()
    f["abs_eta"] = np.abs(-np.log(np.tan(theta / 2.0)))
    f["sin_phi"] = np.sin(f["filt_phi"])
    f["cos_phi"] = np.cos(f["filt_phi"])
    qop = f["filt_qop"].to_numpy()
    f["filt_pt"] = np.where(qop != 0, np.abs(np.sin(theta) / np.where(qop != 0, qop, 1.0)), UNLIMITED)
    f["r"] = np.hypot(f["x"], f["y"])

    # seed context
    se = dump.seeds
    rows = s.seed_row
    for c in ["seed_type", "init_pt", "init_eta", "init_phi", "init_theta", "init_qop", "init_loc0", "init_loc1"]:
        name = c if c == "seed_type" else f"seed_{c}"
        f[name] = se[c].to_numpy().astype(np.float64)[rows]
    nmeas = dump.seed_measurements.groupby(["run", "event", "seed_type", "seed_index"]).size()
    key = pd.MultiIndex.from_frame(se[["run", "event", "seed_type", "seed_index"]])
    f["seed_n_meas"] = nmeas.reindex(key, fill_value=0).to_numpy().astype(np.float64)[rows]
    return f
