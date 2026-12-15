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


def _table(path, events, rng):
    n = 100 * len(events)
    X = rng.normal(size=(n, len(sf.BASE))).astype(np.float32)
    with h5py.File(path, "w") as h:
        h["features"] = X
        h["feature_names"] = np.array(sf.BASE, dtype="S")
        h["labels/trainable"] = np.ones(n, np.int8)
        h["labels/y_safe"] = (X[:, 1] > 0).astype(np.int8)
        h["labels/n_states"] = np.full(n, 5, np.int32)
        h["keys/seed_type"] = np.zeros(n, np.int32)
        h["keys/run"] = np.ones(n, np.uint64)
        h["keys/event"] = np.repeat(np.array(events, np.uint64), 100)


def test_explicit_split(tmp_path):
    rng = np.random.default_rng(2)
    for name, evs in (("a", [0, 1, 2]), ("b", [3, 4]), ("v", [5]), ("t", [6, 7])):
        _table(tmp_path / f"{name}.h5", evs, rng)
    out = tmp_path / "run"
    sf.main(["--train", str(tmp_path / "a.h5"), str(tmp_path / "b.h5"), "--val", str(tmp_path / "v.h5"),
             "--test", str(tmp_path / "t.h5"), "-o", str(out), "--max-epochs", "3", "--threads", "1"])
    m = json.load(open(out / "metrics.json"))
    assert m["events"] == {"train": 5, "val": 1, "test": 2} and m["seeds"]["test"] == 200


def test_explicit_split_rejects_shared_events(tmp_path):
    rng = np.random.default_rng(3)
    for name, evs in (("a", [0, 1]), ("v", [2]), ("t", [1, 3])):
        _table(tmp_path / f"{name}.h5", evs, rng)
    with pytest.raises(ValueError, match="more than one"):
        sf.main(["--train", str(tmp_path / "a.h5"), "--val", str(tmp_path / "v.h5"),
                 "--test", str(tmp_path / "t.h5"), "-o", str(tmp_path / "r")])


def test_args_exclusive(tmp_path):
    with pytest.raises(SystemExit):
        sf.main(["--data", "x.h5", "--train", "y.h5", "-o", str(tmp_path)])
    with pytest.raises(SystemExit):
        sf.main(["--train", "y.h5", "--val", "v.h5", "-o", str(tmp_path)])
