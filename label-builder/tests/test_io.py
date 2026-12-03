"""Reader / writer tests: real athena C++ writer -> ROOT -> reader -> builder -> HDF5."""

import os
import shutil
import subprocess

import numpy as np
import pytest

from branchlabels import schema
import json

import build_labels
from branchlabels.build import build, build_file
from branchlabels.reader import read_dump

ATHENA_PKG = os.environ.get(
    "ACTSTRACKRECO_SRC", "/workspace/athena/Tracking/Acts/ActsTrackReconstruction")
FIXTURE_SRC = os.path.join(os.path.dirname(__file__), "cpp", "write_fixture.cxx")
REAL_DUMP = os.environ.get("BRANCH_DUMP_5EVT", "/workspace/branch_dump.root")


@pytest.fixture(scope="session")
def cpp_fixture(tmp_path_factory):
    if not (shutil.which("g++") and shutil.which("root-config") and os.path.isdir(ATHENA_PKG)):
        pytest.skip("needs g++, root-config and the athena ActsTrackReconstruction sources")
    d = tmp_path_factory.mktemp("cpp")
    exe, out = d / "write_fixture", d / "fixture.root"
    flags = subprocess.run(["root-config", "--cflags", "--libs"], capture_output=True, text=True,
                           check=True).stdout.split()
    subprocess.run(["g++", "-std=c++20", f"-I{ATHENA_PKG}", FIXTURE_SRC,
                    os.path.join(ATHENA_PKG, "src/detail/BranchDumpWriter.cxx"), *flags, "-o", str(exe)],
                   check=True)
    subprocess.run([str(exe), str(out)], check=True)
    return str(out)


def test_cpp_written_dump_reads_and_labels(cpp_fixture):
    dump = read_dump(cpp_fixture)
    assert dump.meta["num_measurements_cut_off"] == [3]
    assert len(dump.seeds) == 8 and len(dump.states) == 20 and len(dump.event_info) == 2
    assert dump.states["stop_result"].dtype == np.int8
    r = build(dump)
    assert r.problems == []
    lab = r.labels.assign(seed_type=dump.states["seed_type"].to_numpy(),
                          seed_index=dump.states["seed_index"].to_numpy(),
                          state_index=dump.states["state_index"].to_numpy())
    lab = lab[dump.states["event"].to_numpy() == 1001]
    fork = lab[(lab.seed_type == 0) & (lab.seed_index == 0)].set_index("state_index")
    assert fork["y_desc"].to_dict() == {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1}
    assert fork.loc[1, "n_desc_terminal"] == 3
    keep = lab[(lab.seed_type == 1) & (lab.seed_index == 0)]
    assert keep["term"].tolist() == [schema.TERM_NONE, schema.TERM_KEEP]
    assert keep["y_corbin_dk"].tolist() == [-1, -1] and keep["y_corbin_d"].tolist() == [0, -1]
    err = lab[(lab.seed_type == 1) & (lab.seed_index == 1)]
    assert err["y_desc"].tolist() == [1, 1] and err["term"].tolist()[-1] == schema.TERM_LOST


def _read_h5(path):
    import h5py
    with h5py.File(path) as h:
        return {"X": h["features"][:], "names": [n.decode() for n in h["feature_names"][:]],
                "parent": h["parent_row"][:],
                "keys": {k: h[f"keys/{k}"][:] for k in h["keys"]},
                "labels": {k: h[f"labels/{k}"][:] for k in h["labels"]},
                "cat": [c.decode() for c in h["categorical_features"][:]],
                "summary": json.loads(h.attrs["summary"])}


@pytest.mark.parametrize("per_chunk", [1, 10])
def test_h5_matches_in_memory_build(cpp_fixture, tmp_path, per_chunk):
    dump = read_dump(cpp_fixture)
    r = build(dump)
    path = tmp_path / "out.h5"
    build_file(cpp_fixture, str(path), events_per_chunk=per_chunk)
    h = _read_h5(path)
    assert h["X"].shape == (len(dump.states), len(h["names"])) and h["X"].dtype == np.float32
    np.testing.assert_array_equal(h["X"], r.features.to_numpy(np.float32))
    np.testing.assert_array_equal(h["parent"], r.structure.parent_row)
    for k, v in h["labels"].items():
        np.testing.assert_array_equal(v, r.labels[k].to_numpy(), err_msg=k)
    # parent_row points at the parent state of the same seed and event
    has = h["parent"] >= 0
    for k in ("run", "event", "seed_type", "seed_index"):
        np.testing.assert_array_equal(h["keys"][k][h["parent"][has]], h["keys"][k][has])
    np.testing.assert_array_equal(h["keys"]["state_index"][h["parent"][has]],
                                  dump.states["parent_index"].to_numpy()[has])
    assert "seed_type" in h["cat"]
    assert h["summary"]["events"] == 2 and h["summary"]["state_rows"] == len(dump.states)


def test_cli_writes_only_on_success(cpp_fixture, tmp_path):
    out = tmp_path / "cli.h5"
    assert build_labels.main([cpp_fixture, "-o", str(out)]) == 0 and out.exists()
    assert build_labels.main([cpp_fixture, "--check-only"]) == 0
    assert build_labels.main([str(tmp_path / "missing.root"), "--check-only"]) != 0


def test_features_derived_values(cpp_fixture):
    dump = read_dump(cpp_fixture)
    f = build(dump).features
    assert (f["holes_left"] == 1 - dump.states["n_holes"].to_numpy()).all()
    assert (f["holes_outliers_left"] == 99.0).all()          # cut off -> UNLIMITED
    np.testing.assert_allclose(f["abs_eta"], -np.log(np.tan(0.5)), rtol=1e-6)
    np.testing.assert_allclose(f["filt_pt"], np.sin(1.0) / 0.001, rtol=1e-4)
    np.testing.assert_allclose(f["chi2_ndf"], 0.75, rtol=1e-6)
    assert (f["n_track_states"] >= 1).all()
    assert f.loc[0, "seed_n_meas"] == 3


def test_delta_phi_wraps():
    from synth import C, D, make_dump
    d = make_dump([{"states": [(0, -1, C), (1, 0, D)],
                    "state_overrides": {0: {"pred_phi": 3.1, "filt_phi": -3.1}}}])
    f = build(d).features
    assert f.loc[0, "delta_phi_circular"] == pytest.approx(2 * np.pi - 6.2, abs=1e-5)


@pytest.mark.skipif(not os.path.exists(REAL_DUMP), reason="real 5-event dump not available")
def test_real_dump_chunked_equals_whole(tmp_path):
    whole = build(read_dump(REAL_DUMP))
    path = tmp_path / "real.h5"
    build_file(REAL_DUMP, str(path), events_per_chunk=2)
    h = _read_h5(path)
    np.testing.assert_array_equal(h["parent"], whole.structure.parent_row)
    np.testing.assert_array_equal(h["labels"]["y_desc"], whole.labels["y_desc"].to_numpy())
    np.testing.assert_array_equal(h["X"], whole.features.to_numpy(np.float32))


@pytest.mark.skipif(not os.path.exists(REAL_DUMP), reason="real 5-event dump not available")
def test_real_5evt_dump_matches_alg_statistics():
    """Regression on the first athena dump; numbers are from ActsTrackFindingAlg's stats table."""
    dump = read_dump(REAL_DUMP)
    r = build(dump)
    assert r.problems == []
    term = r.labels["term"].to_numpy()
    assert (term == schema.TERM_DROP).sum() == 8624             # "Cannot find track"
    assert ((term == schema.TERM_KEEP) | (term == schema.TERM_NATURAL)).sum() == 14563   # "CKF tracks"
    assert r.structure.tip_sel.sum() == 10969                    # "resolved tracks"
    assert len(dump.seeds) == 28170                              # "Input seeds"
    assert np.isfinite(r.features.to_numpy(np.float32)).all()
