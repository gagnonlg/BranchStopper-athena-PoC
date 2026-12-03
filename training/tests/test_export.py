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

from model1c.data import Preprocessor, load_split  # noqa: E402
from model1c.export import (export_run, gru_reference, load_export, preprocess,  # noqa: E402
                            torch_logits, write_export)
from model1c.model import GRUStopper  # noqa: E402

FEATS = FEATURES[:-1] + ["const"]          # keep a zero-variance feature: std=1 policy


@pytest.fixture
def run(tmp_path):
    """A fake training run: random weights, preprocessing fitted on synthetic data."""
    h5 = write_h5(tmp_path / "d.h5", [1, 2], fork_prob=0.3, seed=7)
    s = load_split("train", [h5], FEATS, "y_desc")
    prep = Preprocessor.fit(s.x, np.ones(len(s), bool), FEATS)
    torch.manual_seed(3)
    net = GRUStopper(len(FEATS), 8)
    with torch.no_grad():                       # larger weights so the gates are not all ~0.5
        for p in net.parameters():
            p.mul_(4.0)
    rd = tmp_path / "run"
    rd.mkdir()
    torch.save({"state_dict": net.state_dict(), "features": FEATS, "hidden_size": 8}, rd / "model1c_best.pt")
    (rd / "preprocessing.json").write_text(json.dumps(prep.to_json()))
    (rd / "metrics.json").write_text(json.dumps({"stop_reason": "max_epochs", "eval": {"test": {"auroc": 0.5}}}))
    return rd, h5, net, prep


def test_weights_roundtrip_exact(run, tmp_path):
    rd, h5, net, _ = run
    out = tmp_path / "m.json"
    write_export(export_run(rd, h5=h5), out)
    doc = load_export(out)
    m = doc["model"]
    H, F = m["hidden_size"], m["input_size"]
    sd = net.state_dict()
    np.testing.assert_array_equal(np.float32(m["weight_ih"]).reshape(3 * H, F), sd["gru.weight_ih_l0"].numpy())
    np.testing.assert_array_equal(np.float32(m["weight_hh"]).reshape(3 * H, H), sd["gru.weight_hh_l0"].numpy())
    np.testing.assert_array_equal(np.float32(m["bias_ih"]), sd["gru.bias_ih_l0"].numpy())
    np.testing.assert_array_equal(np.float32(m["bias_hh"]), sd["gru.bias_hh_l0"].numpy())
    np.testing.assert_array_equal(np.float32(m["head_weight"]), sd["head.weight"].numpy().ravel())
    assert np.float32(m["head_bias"]) == sd["head.bias"].numpy()[0]
    assert doc["features"] == FEATS


def test_reference_sequences_match_torch(run, tmp_path):
    rd, h5, net, prep = run
    doc = export_run(rd, h5=h5, n_h5_paths=5)
    seqs = doc["reference"]["sequences"]
    assert sum(s["name"].startswith("h5_") for s in seqs) == 5
    assert sum(s["name"].startswith("synthetic_") for s in seqs) == 4
    for s in seqs:
        x_raw = np.float32(s["x_raw"])
        x = preprocess(x_raw, prep)
        np.testing.assert_array_equal(np.float32(s["x_preprocessed"]), x)
        np.testing.assert_allclose(torch_logits(net, x), s["logit"], rtol=0, atol=1e-6)
        np.testing.assert_allclose(1 / (1 + np.exp(-np.asarray(s["logit"]))), s["p_safe"], rtol=0, atol=1e-12)
        if "keys" in s:
            assert len(s["keys"]["rows"]) == s["length"]
    # the outputs are not degenerate (a constant p would hide layout bugs)
    p = np.concatenate([s["p_safe"] for s in seqs])
    assert p.std() > 0.05


def test_numpy_reference_independent_of_export(run):
    """gru_reference on the exported weights == torch, including state inheritance across a split."""
    rd, h5, net, prep = run
    doc = export_run(rd, n_synthetic=2)
    x = np.float32(doc["reference"]["sequences"][0]["x_preprocessed"])
    lt = torch_logits(net, x)
    full, hs = gru_reference(x, doc["model"])
    np.testing.assert_allclose(full, lt, atol=1e-5, rtol=0)
    k = 7                                       # child continues from parent's hidden state
    tail, _ = gru_reference(x[k:], doc["model"], h0=hs[k - 1])
    np.testing.assert_allclose(tail, full[k:], atol=1e-12, rtol=0)


def test_synthetic_inputs_exercise_clipping(run):
    rd, _, _, prep = run
    doc = export_run(rd)
    x = np.concatenate([np.float32(s["x_raw"]) for s in doc["reference"]["sequences"]])
    cont = ~np.asarray(prep.binary)
    lo, hi = prep.minimum[cont], prep.maximum[cont]
    assert (x[:, cont] < lo).any() and (x[:, cont] > hi).any()
    b = np.asarray(prep.binary)
    assert np.isin(x[:, b], (0, 1)).all()


def test_preprocessing_block(run):
    rd, _, _, prep = run
    p = export_run(rd)["preprocessing"]
    assert p["binary"] == prep.binary
    np.testing.assert_array_equal(p["std"], prep.std)
    j = FEATS.index("const")
    assert p["std"][j] == 1.0


def test_cli(run, tmp_path):
    import export_model1c
    rd, h5, _, _ = run
    out = tmp_path / "cli.json"
    assert export_model1c.main([str(rd), "-o", str(out), "--h5", str(h5)]) == 0
    doc = load_export(out)
    assert doc["provenance"]["sha256"]["model1c_best.pt"]
    assert doc["provenance"]["metrics"]["auroc"] == {"test": 0.5}
    assert export_model1c.main([str(rd), "-o", str(out)]) == 2          # refuses to overwrite
    assert export_model1c.main([str(rd), "-o", str(out), "--force"]) == 0


def test_rejects_feature_mismatch(run):
    rd, _, _, _ = run
    d = json.loads((rd / "preprocessing.json").read_text())
    d["features"] = d["features"][::-1]
    (rd / "preprocessing.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match="disagree"):
        export_run(rd)
