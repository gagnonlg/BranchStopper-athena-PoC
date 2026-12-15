"""Seed table (branchlabels/seeds.py, build_seed_table.py)."""

import json
import os

import h5py
import numpy as np
import pytest

import build_seed_table as cli
from branchlabels import schema
from branchlabels.labels import FatalDumpError
from branchlabels.seeds import BASE_FEATURES, CONTEXT_FEATURES, build_seed_table
from synth import ACC, C, D, NAT, SEL_FAIL, SHARED, make_dump

REAL_DUMP = os.environ.get("BRANCH_DUMP_5EVT", "/workspace/branch_dump.root")

CHAIN_TIP = [(0, -1, C), (1, 0, C), (2, 1, C)]


def _dump():
    return make_dump([
        # 0: selected track
        dict(states=CHAIN_TIP, tips=[(2, NAT)], cands=[(2, ACC, 1)], seed_meas=[1, 2, 3]),
        # 1: candidate rejected by the shared-hit cut; shares meas 2 and 3 with seed 0
        dict(states=CHAIN_TIP, tips=[(2, NAT)], cands=[(2, SHARED, 0)], seed_meas=[2, 3, 4], seed_type=1),
        # 2: CKF found nothing (dropped)
        dict(states=[(0, -1, C), (1, 0, D)], seed_meas=[3, 5, 6, -1]),
        # 3: duplicate seed, never run
        dict(status=schema.SEED_DUPLICATE, seed_meas=[7, 8, 9]),
        # 4: selection failure
        dict(states=CHAIN_TIP, tips=[(2, NAT)], cands=[(2, SEL_FAIL, 0)], seed_meas=[10, 11, 12],
             init=dict(init_pt=2500.0, init_eta=-1.5, init_qop=-0.0004, init_loc0=-0.3)),
    ])


def test_labels_and_counts():
    f, k, lab = build_seed_table(_dump())
    assert lab.trainable.tolist() == [1, 1, 1, 0, 1]
    assert lab.y_selected.tolist() == [1, 0, 0, -1, 0]
    assert lab.y_safe.tolist() == [0, 1, 1, -1, 1]
    assert lab.n_states.tolist() == [3, 3, 2, 0, 3]
    assert lab.n_candidates.tolist() == [1, 1, 0, 0, 1]
    assert lab.n_accepted.tolist() == [1, 0, 0, 0, 0]
    assert k.seed_type.tolist() == [0, 1, 0, 0, 0]
    assert list(f.columns) == BASE_FEATURES + CONTEXT_FEATURES


def test_base_features():
    f, _, _ = build_seed_table(_dump(), context=False)
    assert list(f.columns) == BASE_FEATURES
    assert f.n_seed_meas.tolist() == [3, 3, 4, 3, 3]          # invalid index still counts, like SeedContext
    r = f.iloc[4]
    assert r.abs_init_eta == pytest.approx(1.5) and r.init_charge == -1 and r.abs_init_loc0 == pytest.approx(0.3)
    assert r.log_init_pt == pytest.approx(np.log(2500.0))


def test_context_features():
    f, _, _ = build_seed_table(_dump())
    # meas users: 1->{0}, 2->{0,1}, 3->{0,1,2}, 4->{1}, 5,6->{2}; -1 ignored
    assert f.ctx_n_seeds_sharing.tolist() == [2, 2, 2, 0, 0]
    assert f.ctx_max_meas_users.tolist() == [2, 2, 2, 0, 0]
    assert f.ctx_frac_meas_shared.tolist() == pytest.approx([2 / 3, 2 / 3, 1 / 3, 0, 0])


def test_context_is_per_event():
    a = make_dump([dict(seed_meas=[1, 2, 3])], event=1)
    b = make_dump([dict(seed_meas=[1, 2, 3])], event=2)
    from synth import concat_dumps
    f, _, _ = build_seed_table(concat_dumps([a, b]))
    assert f.ctx_n_seeds_sharing.tolist() == [0, 0]


def test_unsampled_seed():
    d = make_dump([dict(states=CHAIN_TIP, tips=[(2, NAT)], cands=[(2, ACC, 1)]), dict(sampled=0)])
    with pytest.raises(FatalDumpError, match="sampled"):
        build_seed_table(d)
    _, _, lab = build_seed_table(d, context=False)
    assert lab.trainable.tolist() == [1, 0] and lab.y_selected.tolist() == [1, -1]


def test_outside_tf_needs_ambi():
    d = make_dump([dict(states=CHAIN_TIP, tips=[(2, NAT)], cands=[(2, ACC, -1)])],
                  meta={"ambi_strategy": schema.AMBI_OUTSIDE_TF})
    with pytest.raises(FatalDumpError, match="--ambi"):
        build_seed_table(d)


@pytest.mark.skipif(not os.path.exists(REAL_DUMP), reason="needs the 5-event dump")
def test_real_dump(tmp_path):
    out = tmp_path / "s.h5"
    assert cli.main([REAL_DUMP, "-o", str(out), "--events-per-chunk", "2"]) == 0
    with h5py.File(out) as h:
        summ = json.loads(h.attrs["summary"])
        tr = h["labels/trainable"][:] == 1
        assert tr.sum() == 23187 and h["features"].shape == (28170, len(BASE_FEATURES) + len(CONTEXT_FEATURES))
        # ActsTrackFindingAlg statistics table: 10969 resolved tracks, each from exactly one seed
        assert h["labels/n_selected"][:].sum() == 10969 and (h["labels/y_selected"][tr] == 1).sum() == 10969
        assert (h["labels/n_selected"][:] <= 1).all()
    assert summ["status"]["duplicate"] == 4689 and summ["status"]["no_params"] == 294
    assert summ["safe_seed_state_share"] == pytest.approx(0.3481, abs=1e-4)
