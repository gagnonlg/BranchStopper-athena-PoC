import json
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from synth import FEATURES, write_h5  # noqa: E402

from model1c.data import Paths, Preprocessor, load_split  # noqa: E402
from model1c.export import export_run, preprocess, torch_logits, write_export  # noqa: E402
from model1c.model import GRUStopper  # noqa: E402

uproot = pytest.importorskip("uproot")
KEYS = ["run", "event", "seed_type", "seed_index", "state_index"]


@pytest.fixture
def setup(tmp_path):
    """Synthetic forest (with forks), a random model export, torch p_safe for every row."""
    h5 = write_h5(tmp_path / "l.h5", [1, 2], fork_prob=0.4, seed=5)
    s = load_split("x", [h5], FEATURES, "y_desc")
    prep = Preprocessor.fit(s.x, np.ones(len(s), bool), FEATURES)
    torch.manual_seed(1)
    net = GRUStopper(len(FEATURES), 8)
    with torch.no_grad():
        for p in net.parameters():
            p.mul_(3.0)
    rd = tmp_path / "run"
    rd.mkdir()
    torch.save({"state_dict": net.state_dict(), "features": FEATURES, "hidden_size": 8}, rd / "model1c_best.pt")
    (rd / "preprocessing.json").write_text(json.dumps(prep.to_json()))
    mj = tmp_path / "m.json"
    write_export(export_run(rd), mj)
    # torch along every root->leaf path
    paths = Paths.build(s.parent)
    idx = paths.index_matrix(paths.leaves)
    x = preprocess(s.x, prep)
    p_torch = np.full(len(s), np.nan)
    for row in idx:
        r = row[row >= 0]
        p_torch[r] = 1 / (1 + np.exp(-torch_logits(net, x[r])))
    assert np.isfinite(p_torch).all()
    return tmp_path, h5, mj, s, p_torch


def write_dump(path, s, ml, threshold=0.6):
    perm = np.random.default_rng(0).permutation(len(s))      # dump row order differs from the h5
    k = s.keys[perm]
    with uproot.recreate(path) as f:
        f["meta"] = json.dumps({"ml_branch_stopper_threshold": threshold, "ml_branch_stopper_model": "m.json"})
        f["states"] = {**{n: k[:, i] for i, n in enumerate(KEYS)}, "ml_p_safe": ml[perm].astype(np.float32)}


def test_gru_forest_matches_torch(setup):
    from compare_shadow import gru_forest
    _, _, mj, s, p_torch = setup
    doc = json.loads(mj.read_text())
    pp = doc["preprocessing"]
    prep = Preprocessor(doc["features"], pp["binary"], *(np.asarray(pp[k]) for k in ("minimum", "maximum", "mean", "std")))
    p = gru_forest(preprocess(s.x, prep), s.parent, Paths.build(s.parent).depth, doc["model"])
    np.testing.assert_allclose(p, p_torch, atol=1e-6, rtol=0)


def test_compare_ok_and_failures(setup):
    from compare_shadow import compare
    tmp, h5, mj, s, p_torch = setup
    good = np.where(s.eligible, p_torch, -1.0).astype(np.float32)
    write_dump(tmp / "ok.root", s, good)
    r = compare(mj, h5, tmp / "ok.root")
    assert r["ok"] and r["scored"] == int(s.eligible.sum()) and r["max_abs_dp"] < 1e-6
    assert r["threshold"] == 0.6 and r["decision_disagreements"] == 0

    bad = good.copy()
    bad[np.flatnonzero(s.eligible)[3]] += 0.01                 # one wrong score
    write_dump(tmp / "bad.root", s, bad)
    r = compare(mj, h5, tmp / "bad.root")
    assert not r["ok"] and r["n_dp_above_tol"] == 1

    missing = good.copy()
    missing[np.flatnonzero(s.eligible)[0]] = -1.0              # an eligible row not scored
    write_dump(tmp / "miss.root", s, missing)
    r = compare(mj, h5, tmp / "miss.root")
    assert not r["ok"] and not r["scored_equals_eligible"]


def test_cli_exit_code(setup):
    import compare_shadow
    tmp, h5, mj, s, p_torch = setup
    write_dump(tmp / "ok.root", s, np.where(s.eligible, p_torch, -1.0))
    assert compare_shadow.main([str(mj), str(h5), str(tmp / "ok.root"), "--threshold", "0.5"]) == 0
