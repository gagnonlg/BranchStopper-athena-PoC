import numpy as np
import pytest

from branchlabels import schema
from branchlabels.build import build
from branchlabels.labels import FatalDumpError
from synth import ACC, C, D, K, KEEP_END, NAT, SEL_FAIL, SHARED, make_dump


def labels_by_state(dump, seed=0):
    r = build(dump)
    lab = r.labels.copy()
    lab["state_index"] = dump.states["state_index"].to_numpy()
    lab["seed_index"] = dump.states["seed_index"].to_numpy()
    return r, lab[lab["seed_index"] == seed].set_index("state_index")


def test_chain_selected_natural_track_all_unsafe():
    d = make_dump([{"states": [(0, -1, C), (1, 0, C), (2, 1, C)], "tips": [(2, NAT)], "cands": [(2, ACC, 1)]}])
    _, lab = labels_by_state(d)
    assert lab["y_desc"].tolist() == [0, 0, 0]
    assert lab["eligible"].tolist() == [1, 1, 1]
    # Corbin: (0, eventually=0, final=1) -> negative
    assert lab["y_corbin_dk"].tolist() == [0, 0, 0]
    assert lab["y_corbin_d"].tolist() == [0, 0, 0]
    assert lab["n_desc_states"].tolist() == [2, 1, 0]
    assert lab["depth"].tolist() == [0, 1, 2]


def test_chain_dropped_is_safe_and_drop_row_not_eligible():
    d = make_dump([{"states": [(0, -1, C), (1, 0, C), (2, 1, D)]}])
    _, lab = labels_by_state(d)
    assert lab["y_desc"].tolist() == [1, 1, 1]
    assert lab["eligible"].tolist() == [1, 1, 0]
    assert lab["y_corbin_dk"].tolist() == [1, 1, -1]
    assert lab["y_corbin_d"].tolist() == [1, 1, -1]
    assert lab.loc[0, "n_desc_drop"] == 1 and lab.loc[0, "n_desc_terminal"] == 1


def test_fork_labels_follow_descendants():
    #        0
    #        |
    #        1
    #      / | \
    #     2  3  4        2: natural, selected; 3: dropped; 4 -> 5: natural, not selected
    #           |
    #           5
    d = make_dump([{"states": [(0, -1, C), (1, 0, C), (2, 1, C), (3, 1, D), (4, 1, C), (5, 4, C)],
                    "tips": [(2, NAT), (5, NAT)],
                    "cands": [(2, ACC, 1), (5, SEL_FAIL, 0)]}])
    _, lab = labels_by_state(d)
    assert lab["y_desc"].to_dict() == {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1}
    assert lab.loc[0, "n_desc_terminal"] == 3
    assert lab.loc[0, "n_desc_selected"] == 1
    assert (lab.loc[0, "n_desc_drop"], lab.loc[0, "n_desc_natural"]) == (1, 2)
    assert lab.loc[0, "n_desc_states"] == 5
    assert lab.loc[1, "height"] == 2
    # 4, 5: never stopped and never selected -> Corbin (0,0,0), excluded
    assert lab.loc[4, "y_corbin_dk"] == -1 and lab.loc[5, "y_corbin_d"] == -1
    # 0, 1: final selected, not all descendants stopped -> Corbin negative
    assert lab.loc[1, "y_corbin_dk"] == 0


def test_keep_selected_is_corbin_ambiguous_only_with_keep_in_stopset():
    # (0,1,1): every descendant stopped (Keep), and the Keep track is selected
    d = make_dump([{"states": [(0, -1, C), (1, 0, C), (2, 1, K)], "tips": [(2, KEEP_END)],
                    "cands": [(2, ACC, 1)]}])
    _, lab = labels_by_state(d)
    assert lab["y_desc"].tolist() == [0, 0, 0]
    assert lab["eligible"].tolist() == [1, 1, 0]
    assert lab["eventually_stop_dk"].tolist() == [1, 1, 1]
    assert lab["y_corbin_dk"].tolist() == [-1, -1, -1]
    assert lab["y_corbin_d"].tolist() == [0, 0, -1]


def test_eventually_stop_is_and_over_descendants():
    # one Drop leaf + one unselected Keep leaf
    d = make_dump([{"states": [(0, -1, C), (1, 0, D), (2, 0, K)], "tips": [(2, KEEP_END)],
                    "cands": [(2, SEL_FAIL, 0)]}])
    _, lab = labels_by_state(d)
    assert lab.loc[0, "eventually_stop_dk"] == 1
    assert lab.loc[0, "eventually_stop_d"] == 0
    assert lab.loc[0, "y_corbin_dk"] == 1     # (0,1,0)
    assert lab.loc[0, "y_corbin_d"] == -1     # (0,0,0)
    assert lab.loc[0, "y_desc"] == 1


@pytest.mark.parametrize("tip1_cands", [[(1, SEL_FAIL, 0), (1, ACC, 1)], [(1, ACC, 1), (1, SEL_FAIL, 0)]])
def test_any_selected_candidate_marks_the_branch(tip1_cands):
    # tip 1 has a rejected and an accepted stitched candidate (either order); tip 2 only rejected ones
    d = make_dump([{"states": [(0, -1, C), (1, 0, C), (2, 0, C)], "tips": [(1, NAT), (2, NAT)],
                    "cands": tip1_cands + [(2, SHARED, 0), (2, SEL_FAIL, 0)]}])
    r, lab = labels_by_state(d)
    assert lab["y_desc"].to_dict() == {0: 0, 1: 0, 2: 1}
    assert r.structure.tip_sel.tolist() == [1, 0]


def test_seeds_are_independent():
    d = make_dump([{"states": [(0, -1, C), (1, 0, C)], "tips": [(1, NAT)], "cands": [(1, ACC, 1)]},
                   {"states": [(0, -1, C), (1, 0, D)]}])
    r, lab1 = labels_by_state(d, seed=1)
    assert lab1["y_desc"].tolist() == [1, 1]
    assert r.structure.parent_row.tolist() == [-1, 0, -1, 2]


def test_ckf_error_seed_leaves_are_lost_and_safe():
    d = make_dump([{"status": schema.SEED_CKF_ERROR, "states": [(0, -1, C), (1, 0, C)]}])
    r, lab = labels_by_state(d)
    assert r.problems == []
    assert lab["term"].tolist() == [schema.TERM_NONE, schema.TERM_LOST]
    assert lab["y_desc"].tolist() == [1, 1]
    assert lab["n_desc_lost"].tolist() == [1, 1]


def test_outside_tf_requires_ambi_dump():
    seed = {"states": [(0, -1, C), (1, 0, C)], "tips": [(1, NAT)], "cands": [(1, ACC, -1, 0)]}
    d = make_dump([seed], meta={"ambi_strategy": schema.AMBI_OUTSIDE_TF})
    with pytest.raises(FatalDumpError, match="ambi"):
        build(d)


@pytest.mark.parametrize("kept, expect", [([0], 0), ([], 1)])
def test_outside_tf_joins_ambi_dump(kept, expect):
    import pandas as pd
    amb = pd.DataFrame({"run": np.uint64(1), "event": np.uint64(7), "input_track_index": np.int32(kept)}
                       if kept else {"run": np.array([], np.uint64), "event": np.array([], np.uint64),
                                     "input_track_index": np.array([], np.int32)})
    seed = {"states": [(0, -1, C), (1, 0, C)], "tips": [(1, NAT)], "cands": [(1, ACC, -1, 0)]}
    d = make_dump([seed], meta={"ambi_strategy": schema.AMBI_OUTSIDE_TF}, ambi_selected=amb)
    r = build(d)
    assert r.labels["y_desc"].tolist() == [expect, expect]
