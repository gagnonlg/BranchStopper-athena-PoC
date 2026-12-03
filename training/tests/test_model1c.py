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

from model1c.data import (PathBatcher, Paths, Preprocessor, check_splits,  # noqa: E402
                          check_train_files_disjoint, load_split, resolve_features, target_mask_for)
from model1c.evaluate import simulate_stopping  # noqa: E402
from model1c.model import GRUStopper  # noqa: E402

FEATS = FEATURES[:-1]


def ancestors(parent, r):
    out = []
    while r >= 0:
        out.append(r)
        r = parent[r]
    return out[::-1]


@pytest.fixture(params=[0.0, 0.4], ids=["chain", "tree"])
def split(tmp_path, request):
    p = write_h5(tmp_path / "a.h5", [10, 11], fork_prob=request.param)
    return load_split("train", [p], FEATS, "y_desc")


def test_paths_partition_rows(split):
    paths = Paths.build(split.parent)
    assert np.array_equal(paths.depth, split.depth)
    # every row owned by exactly one leaf, which is a descendant (or itself)
    for r in range(len(split)):
        leaf = paths.owner[r]
        assert r in ancestors(split.parent, leaf)
    assert set(np.unique(paths.owner)) == set(paths.leaves)
    m = paths.index_matrix(paths.leaves)
    for i, leaf in enumerate(paths.leaves):
        row = m[i][m[i] >= 0].tolist()
        assert row == ancestors(split.parent, leaf)


def test_batch_targets_each_once(split):
    mask = target_mask_for(split)
    b = PathBatcher(split, mask)
    batch = b.batch(b.leaves)
    rows = batch["rows"][batch["loss_mask"]]
    assert sorted(rows.tolist()) == np.flatnonzero(mask).tolist()
    assert np.array_equal(batch["y"][batch["loss_mask"]], split.label[rows].astype(np.float32))


def test_path_outputs_equal_per_target_sequences(split):
    """The path formulation must equal Corbin's: one GRU run per target over its own history."""
    torch.manual_seed(0)
    net = GRUStopper(len(FEATS), 8).eval()
    mask = target_mask_for(split)
    b = PathBatcher(split, mask)
    batch = b.batch(b.leaves)
    with torch.no_grad():
        logits = net(torch.from_numpy(batch["x"])).numpy()
    got = dict(zip(batch["rows"][batch["loss_mask"]].tolist(), logits[batch["loss_mask"]].tolist()))
    for r in np.flatnonzero(mask)[::7]:
        seq = torch.from_numpy(split.x[ancestors(split.parent, r)])[None]
        with torch.no_grad():
            ref = net(seq)[0, -1].item()
        assert got[r] == pytest.approx(ref, abs=1e-5)


def test_preprocessor(split):
    x = split.x.copy()
    pp = Preprocessor.fit(x, split.eligible, FEATS)
    j_bin = FEATS.index("is_hole")
    assert pp.binary[j_bin] and not pp.binary[FEATS.index("chi2")]
    raw = x.copy()
    x[0, FEATS.index("chi2")] = 1e9               # out of range -> clipped to TRAIN max
    pp.transform_(x)
    assert np.array_equal(x[:, j_bin], raw[:, j_bin])
    e = split.eligible
    assert np.allclose(x[e][:, FEATS.index("filt_qop")].mean(), 0, atol=1e-5)
    j = FEATS.index("chi2")
    assert x[0, j] == pytest.approx((pp.maximum[j] - pp.mean[j]) / pp.std[j], rel=1e-5)
    assert Preprocessor.from_json(json.loads(json.dumps(pp.to_json()))).to_json() == pp.to_json()


def test_constant_feature_std_one(tmp_path):
    p = write_h5(tmp_path / "a.h5", [1])
    s = load_split("train", [p], FEATURES, "y_desc")
    pp = Preprocessor.fit(s.x, s.eligible, FEATURES)
    assert pp.std[-1] == 1.0
    pp.transform_(s.x)
    assert np.all(s.x[s.eligible, -1] == 0)


def test_target_fraction_deterministic(split):
    a = target_mask_for(split, 0.25, 123)
    assert np.array_equal(a, target_mask_for(split, 0.25, 123))
    assert not (a & ~split.target).any()
    assert 0.1 < a.sum() / split.target.sum() < 0.45


def test_excluded_labels_masked(tmp_path):
    p = write_h5(tmp_path / "a.h5", [1, 2])
    s = load_split("t", [p], FEATS, "y_corbin_dk")
    assert (s.label == -1).any()
    assert not (s.target & (s.label < 0)).any()


def test_overlap_checks(tmp_path):
    a = write_h5(tmp_path / "a.h5", [1, 2])
    b = write_h5(tmp_path / "b.h5", [2, 3])
    with pytest.raises(ValueError, match="both"):
        check_train_files_disjoint([a, b])
    sa, sb = load_split("train", [a], FEATS, "y_desc"), load_split("val", [b], FEATS, "y_desc")
    with pytest.raises(ValueError, match="both"):
        check_splits([sa, sb])
    c = write_h5(tmp_path / "c.h5", [7], cutoff=3)
    with pytest.raises(ValueError, match="numMeasurementsCutOff"):
        check_splits([sa, load_split("test", [c], FEATS, "y_desc")])


def test_resolve_features(tmp_path):
    assert resolve_features("all", FEATURES) == FEATURES
    with pytest.raises(ValueError):
        resolve_features("corbin", FEATURES)
    f = tmp_path / "f.txt"
    f.write_text("chi2  # comment\n\nn_meas\n")
    assert resolve_features(str(f), FEATURES) == ["chi2", "n_meas"]


def test_simulate_stopping_hand_tree(tmp_path):
    #   0 -> 1 -> 2 (leaf, selected)
    #        1 -> 3 -> 4 (leaf, not selected)
    p = write_h5(tmp_path / "a.h5", [1], n_seeds=1)
    s = load_split("t", [p], FEATS, "y_desc")
    s.parent = np.array([-1, 0, 1, 1, 3])
    s.eligible = np.ones(5, bool)
    s.n_desc_states = np.array([4, 3, 0, 1, 0])
    s.n_desc_selected = np.array([1, 1, 1, 0, 0])
    prob = np.array([0.1, 0.1, 0.1, 0.99, 0.99])
    r = simulate_stopping(s, prob, 0.9)
    assert (r["n_stops"], r["states_saved"], r["selected_lost"]) == (1, 1, 0)
    prob[1] = 0.95                                   # stop at 1 masks the stop at 3
    r = simulate_stopping(s, prob, 0.9)
    assert (r["n_stops"], r["states_saved"], r["selected_lost"], r["selected_total"]) == (1, 3, 1, 1)


@pytest.mark.parametrize("fork", [0.0, 0.3])
def test_cli_end_to_end(tmp_path, fork):
    import train_model1c
    tr1 = write_h5(tmp_path / "tr1.h5", [1, 2], fork_prob=fork, seed=1)
    tr2 = write_h5(tmp_path / "tr2.h5", [3, 4], fork_prob=fork, seed=2)
    va = write_h5(tmp_path / "va.h5", [5], fork_prob=fork, seed=3)
    te = write_h5(tmp_path / "te.h5", [6], fork_prob=fork, seed=4)
    feats = tmp_path / "feats.txt"
    feats.write_text("\n".join(FEATS))
    out = tmp_path / "run"
    rc = train_model1c.main(["--train", str(tr1), str(tr2), "--val", str(va), "--test", str(te),
                             "-o", str(out), "--features", str(feats), "--max-epochs", "6", "--lr", "1e-2",
                             "--batch-size", "16", "--accelerator", "cpu"])
    assert rc == 0
    m = json.loads((out / "metrics.json").read_text())
    assert m["n_parameters"] == 3 * 32 * (len(FEATS) + 32) + 6 * 32 + 33
    assert m["eval"]["test"]["auroc"] > 0.6           # chi2 carries the label in the synth data
    assert (out / "model1c_best.pt").exists() and (out / "preprocessing.json").exists()
    assert train_model1c.main(["--train", str(tr1), str(tr2), "--val", str(va), "--test", str(te),
                               "-o", str(out), "--features", str(feats)]) == 2


# --------------------------------------------------------------------------- resume / max-time

@pytest.fixture
def cli_inputs(tmp_path):
    files = [write_h5(tmp_path / f"{n}.h5", ev, fork_prob=0.3, seed=i)
             for i, (n, ev) in enumerate([("tr1", [1, 2]), ("tr2", [3, 4]), ("va", [5]), ("te", [6])])]
    feats = tmp_path / "feats.txt"
    feats.write_text("\n".join(FEATS))
    base = ["--train", str(files[0]), str(files[1]), "--val", str(files[2]), "--test", str(files[3]),
            "--features", str(feats), "--lr", "1e-2", "--batch-size", "16", "--accelerator", "cpu"]
    return tmp_path, files, base


def _weights(run):
    return torch.load(run / "model1c_best.pt")["state_dict"]


def test_resume_equals_uninterrupted(cli_inputs):
    import train_model1c
    tmp, _, base = cli_inputs
    a, b = tmp / "a", tmp / "b"
    assert train_model1c.main(base + ["-o", str(a), "--max-epochs", "5", "--patience", "0"]) == 0
    assert train_model1c.main(base + ["-o", str(b), "--max-epochs", "2", "--patience", "0"]) == 0
    assert train_model1c.main(base + ["-o", str(b), "--max-epochs", "5", "--patience", "0", "--resume"]) == 0
    ma, mb = (json.loads((r / "metrics.json").read_text()) for r in (a, b))
    assert ma["epochs_run"] == mb["epochs_run"] == 5
    assert mb["best_val_loss"] == ma["best_val_loss"]
    wa, wb = _weights(a), _weights(b)
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    assert [x["epochs_after"] for x in mb["attempts"]] == [2, 5]
    assert mb["training_complete"] and mb["stop_reason"] == "max_epochs"


def test_resume_refusals(cli_inputs):
    import train_model1c
    tmp, files, base = cli_inputs
    run = tmp / "run"
    assert train_model1c.main(base + ["-o", str(tmp / "nope"), "--resume"]) == 2       # nothing to resume
    assert train_model1c.main(base + ["-o", str(run), "--max-epochs", "1"]) == 0
    assert train_model1c.main(base + ["-o", str(run), "--max-epochs", "2"]) == 2       # exists, no --resume
    assert train_model1c.main(base + ["-o", str(run), "--resume", "--hidden-size", "8"]) == 2
    write_h5(files[2], [5], fork_prob=0.3, seed=99)                                     # VAL contents changed
    assert train_model1c.main(base + ["-o", str(run), "--resume", "--max-epochs", "2"]) == 2


def test_max_time_then_resume(cli_inputs):
    import train_model1c
    tmp, _, base = cli_inputs
    run = tmp / "run"
    # a 10 ms budget: the first epoch always completes, then the projection says stop
    assert train_model1c.main(base + ["-o", str(run), "--max-epochs", "4", "--patience", "0",
                                      "--max-time", "0:0:0.01"]) == 0
    m = json.loads((run / "metrics.json").read_text())
    assert (m["stop_reason"], m["epochs_run"], m["training_complete"]) == ("max_time", 1, False)
    assert "auroc" in m["eval"]["test"]                                                 # evaluated anyway
    assert train_model1c.main(base + ["-o", str(run), "--max-epochs", "4", "--patience", "0", "--resume"]) == 0
    m = json.loads((run / "metrics.json").read_text())
    assert (m["stop_reason"], m["epochs_run"], m["training_complete"]) == ("max_epochs", 4, True)
    # resuming a finished run only re-evaluates: no extra epoch
    assert train_model1c.main(base + ["-o", str(run), "--max-epochs", "4", "--patience", "0", "--resume"]) == 0
    m2 = json.loads((run / "metrics.json").read_text())
    assert m2["epochs_run"] == 4 and m2["best_val_loss"] == m["best_val_loss"]
    assert [x["stop_reason"] for x in m2["attempts"]] == ["max_time", "max_epochs", "max_epochs"]


def test_parse_hm():
    import train_model1c
    assert train_model1c.parse_hm("3:30") == 3.5 * 3600
    assert train_model1c.parse_hm("0:01:30") == 90
    assert train_model1c.parse_hm("1.5") == 5400
