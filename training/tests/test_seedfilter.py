import json
import os
import sys

import h5py
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import train_seedfilter as sf  # noqa: E402


def test_auc_matches_pairwise():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 5, 200).astype(float)   # many ties
    y = rng.integers(0, 2, 200)
    pos, neg = s[y == 1], s[y == 0]
    brute = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
    assert sf.auc(s, y) == pytest.approx(brute)


def test_split_is_by_event_and_stable():
    ev = np.array([[1, e] for e in np.repeat(np.arange(20), 7)], dtype=np.uint64)
    a = sf.split_events(ev, 0.2, 0.2, 123)
    assert (a == sf.split_events(ev[::-1], 0.2, 0.2, 123)[::-1]).all()
    for e in range(20):
        assert len(set(a[ev[:, 1] == e])) == 1
    assert sorted(np.bincount(a[::7])) == [4, 4, 12]


def test_working_points():
    p = np.array([0.1, 0.6, 0.95, 0.99])
    y = np.array([0, 0, 1, 1])
    st = np.array([10, 10, 5, 5])
    t = np.array([0, 1, 0, 1])
    r = sf.working_points(p, y, st, t, [0.5])[0]
    assert r["drop_frac"] == 0.75 and r["states_saved"] == pytest.approx(20 / 30)
    assert r["sel_lost_n"] == 1 and r["type1_sel_lost"] == 1.0 and r["type0_sel_lost"] == 0.0


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(1)
    n = 3000
    X = rng.normal(size=(n, len(sf.BASE))).astype(np.float32)
    y = (X[:, 1] + 0.3 * rng.normal(size=n) > 0).astype(np.int8)
    f = tmp_path / "s.h5"
    with h5py.File(f, "w") as h:
        h["features"] = X
        h["feature_names"] = np.array(sf.BASE, dtype="S")
        h["labels/trainable"] = np.ones(n, np.int8)
        h["labels/y_safe"] = y
        h["labels/n_states"] = rng.integers(1, 20, n).astype(np.int32)
        h["keys/seed_type"] = (X[:, 0] > 1).astype(np.int32)
        h["keys/run"] = np.ones(n, np.uint64)
        h["keys/event"] = (np.arange(n) // 100).astype(np.uint64)
    out = tmp_path / "run"
    sf.main(["--data", str(f), "-o", str(out), "--max-epochs", "15", "--threads", "1"])
    m = json.load(open(out / "metrics.json"))
    assert m["test_auc"] > 0.9 and m["events"] == {"train": 22, "val": 4, "test": 4}
    assert list(m["single_feature_test_auc"])[0] == "n_seed_meas"
