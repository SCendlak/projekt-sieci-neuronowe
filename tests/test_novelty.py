"""Nowość pozycji, grupy testu uogólniania i drzewo ruchów od pozycji nieosiągalnych."""

import numpy as np
import pytest

from wilk import wolfsheep as ws
from wilk import ws_graph as g
from wilk import ws_novelty as nv
from wilk import ws_tree as wt
from wilk import ws_value as wv
from wilk.nn import Sequential
from wilk.wolfsheep_solve import DATA_DIR


@pytest.fixture(scope="module")
def flags(sol):
    seen_rl = nv.rl_seen_from_export()
    seen_sup = nv.sup_train_mask(sol)
    return nv.novelty_flags(sol, seen_rl, seen_sup)


def test_flag_hierarchy(sol, flags):
    legal = (flags & nv.LEGAL) > 0
    reach = (flags & nv.REACHABLE) > 0
    assert legal.sum() == 2_013_760
    assert reach.sum() == 1_788_326
    assert not (reach & ~legal).any()
    for bit in (nv.SEEN_RL, nv.SEEN_SUP):
        assert not (((flags & bit) > 0) & ~reach).any()  # sieci trenowały tylko na pozycjach osiągalnych
    assert ((flags & nv.SEEN_RL) > 0).sum() == 660_325
    assert ((flags & nv.SEEN_SUP) > 0).sum() == 1_332_139


def test_groups_partition_won_positions(sol, flags):
    won = nv.won_positions(sol)
    assert (sol.value[won] == 1).all() and (sol.depth[won] > 0).all()
    grp = nv.groups(sol, (flags & nv.SEEN_RL) > 0)
    allg = np.concatenate(list(grp.values()))
    assert len(allg) == len(won) and len(np.unique(allg)) == len(won)
    assert not sol.reachable_mask[grp["C"]].any()
    assert sol.reachable_mask[grp["A"]].all() and sol.reachable_mask[grp["B"]].all()


def test_custom_starts(sol):
    starts = nv.custom_starts(sol)
    std = [c for c in starts if c["standard"]]
    assert len(std) == 8 and all(c["winner"] == "owce" for c in std)
    # wilk na wierszu 7 z owcami na starcie i z wilkiem na ruchu: do takiej pozycji nie da się dojść
    novel = [c for c in starts if c["square"][1] == "7" and c["turn"] == "wilk"]
    assert novel and not any(c["reachable"] for c in novel)


def test_keep_win_matches_chosen_children(sol):
    model = Sequential.from_file(DATA_DIR / "td_lam0.7_model.npz")
    won = nv.won_positions(sol)
    part = nv.sample(won[~sol.reachable_mask[won]], 300, np.random.default_rng(0))
    m = nv.keep_win(sol, model, part, 1)
    ch = wv.chosen_children(model, part)
    sheep = part % 2 == ws.SHEEP
    assert m["n_sheep"] == int(sheep.sum())
    assert m["keep_sheep"] == pytest.approx(float((sol.value[ch][sheep] == -1).mean()))


def test_wilson():
    lo, hi = nv.wilson(0, 1000)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0 < hi < 0.004
    lo, hi = nv.wilson(500, 1000)
    assert lo < 0.5 < hi


def test_game_counts_cover_unreachable_states(sol):
    total, sheep = wt.game_counts(sol, min_layer=46)
    idx = np.flatnonzero(sol.possible & ~sol.reachable_mask & ~sol.terminal_mask)
    idx = idx[g.layer_of(idx) >= 46]
    assert len(idx)
    memo: dict = {}
    for i in idx[:: max(1, len(idx) // 40)]:
        t, s = wt.count_recursive(sol, ws.index_to_state(int(i)), memo=memo)
        assert total[i] == t and sheep[i] == s
