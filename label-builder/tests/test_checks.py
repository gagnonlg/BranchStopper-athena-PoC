import pytest

from branchlabels import schema
from branchlabels.build import CheckError, build
from branchlabels.labels import FatalDumpError
from synth import ACC, C, D, K, KEEP_END, NAT, make_dump

GOOD = {"states": [(0, -1, C), (1, 0, C)], "tips": [(1, NAT)], "cands": [(1, ACC, 1)]}


def problems(seeds, **kw):
    return build(make_dump(seeds, **kw), strict=False).problems


def assert_fails(seeds, pattern, **kw):
    with pytest.raises(CheckError, match=pattern):
        build(make_dump(seeds, **kw))


def test_good_dump_has_no_problems():
    assert problems([GOOD]) == []


def test_missing_parent():
    assert_fails([{"states": [(0, -1, C), (1, 7, D)]}], "parent_index is not a state")


def test_cycle():
    assert_fails([{"states": [(0, -1, D), (1, 2, C), (2, 1, C)]}], "not reachable from a root")


def test_stopped_state_with_children():
    assert_fails([{"states": [(0, -1, D), (1, 0, D)]}], "Drop/Keep states have children")


def test_fork_with_cutoff_one():
    assert_fails([{"states": [(0, -1, C), (1, 0, D), (2, 0, D)]}], "CutOff = 1",
                 meta={"num_measurements_cut_off": [1]})


def test_child_recorded_before_parent():
    assert_fails([{"states": [(1, 0, D), (0, -1, C)]}], "before their parent")


def test_tip_not_a_state():
    assert_fails([{"states": [(0, -1, C)], "tips": [(0, NAT), (5, NAT)], "cands": [(0, ACC, 1)]}],
                 "tips are not states")


def test_tip_with_children():
    assert_fails([{"states": [(0, -1, C), (1, 0, D)], "tips": [(0, NAT)], "cands": [(0, ACC, 1)]}],
                 "tips have children")


def test_keep_tip_must_have_keep_stop():
    assert_fails([{"states": [(0, -1, C)], "tips": [(0, KEEP_END)], "cands": [(0, ACC, 1)]}],
                 "Keep tips whose stop_result")


def test_keep_state_not_returned():
    assert_fails([{"states": [(0, -1, C), (1, 0, K)]}], "Keep states not returned")


def test_unreturned_leaf_outside_ckf_error():
    assert_fails([{"states": [(0, -1, C), (1, 0, C)]}], "neither dropped nor returned")


def test_states_in_duplicate_seed():
    assert_fails([{"status": schema.SEED_DUPLICATE, "states": [(0, -1, D)]}], "never ran CKF")


def test_candidate_for_unknown_tip():
    assert_fails([{**GOOD, "cands": [(1, ACC, 1), (9, ACC, 1)]}], "first_tip is not a first track")


def test_during_tf_output_count_mismatch():
    assert_fails([GOOD], "DURING_TF", n_output_tracks=2)


def test_end_of_tf_output_count():
    seed = {"states": [(0, -1, C), (1, 0, C), (2, 0, C)], "tips": [(1, NAT), (2, NAT)],
            "cands": [(1, ACC, 1), (2, ACC, 0)]}
    meta = {"ambi_strategy": schema.AMBI_END_OF_TF}
    assert problems([seed], meta=meta, n_output_tracks=1) == []
    assert_fails([seed], "END_OF_TF", meta=meta, n_output_tracks=2)


def test_duplicate_state_key_is_fatal():
    with pytest.raises(FatalDumpError, match="duplicate"):
        build(make_dump([{"states": [(0, -1, C), (0, -1, D)]}]))


def test_non_finite_values():
    seed = {**GOOD, "state_overrides": {1: {"chi2": float("nan")}}}
    assert_fails([seed], "non-finite")
