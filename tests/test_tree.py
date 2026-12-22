"""Testy drzewa ruchów: liczby partii (programowanie dynamiczne kontra rekurencja), filtry, wybór sieci."""

import numpy as np
import pytest

from wilk import wolfsheep as ws
from wilk import ws_graph as g
from wilk import ws_tree as wt
from wilk import ws_value as wv
from wilk.nn import Sequential
from wilk.wolfsheep_solve import DATA_DIR

LATE = 40  # warstwy od tej w górę: małe poddrzewa, rekurencja jest szybka


@pytest.fixture(scope="module")
def counts(sol):
    return wt.game_counts(sol)


@pytest.fixture(scope="module")
def late(sol):
    idx = np.flatnonzero(sol.reachable_mask & ~sol.terminal_mask)
    return idx[g.layer_of(idx) >= LATE]


@pytest.fixture(scope="module")
def rl(sol, late):
    model = Sequential.from_file(DATA_DIR / "td_lam0.7_model.npz")
    return model, wt.rl_move_index(sol, model, idx=late)


def test_counts_match_recursion_on_small_subtrees(sol, counts, late):
    total, sheep = counts
    memo: dict = {}
    for i in np.random.default_rng(0).choice(late, 150, replace=False):
        t, s = wt.count_recursive(sol, ws.index_to_state(int(i)), memo=memo)
        assert total[i] == t and sheep[i] == s


def test_parent_is_sum_of_children(sol, counts):
    total, sheep = counts
    idx = np.random.default_rng(1).choice(np.flatnonzero(sol.reachable_mask & ~sol.terminal_mask), 5000, replace=False)
    ch, valid, _, _ = wv.children(idx)
    np.testing.assert_allclose(total[idx], np.where(valid, total[ch], 0).sum(axis=1), rtol=1e-12)
    np.testing.assert_allclose(sheep[idx], np.where(valid, sheep[ch], 0).sum(axis=1), rtol=1e-12)
    term = np.flatnonzero(sol.reachable_mask & sol.terminal_mask)
    assert np.all(total[term] == 1)
    assert np.all(sheep[term] == (g.winner_of(sol, term) == ws.SHEEP))
    start = ws.state_index(ws.initial_state())
    assert 1e32 < total[start] < 1e34 and 0 < sheep[start] < total[start]


def test_rl_index_matches_net_player(sol, rl, late):
    model, idx_rl = rl
    player = wv.NetPlayer(model)
    for i in np.random.default_rng(2).choice(late, 400, replace=False):
        s = ws.index_to_state(int(i))
        assert ws.legal_moves(s)[idx_rl[i]] == player(s)


@pytest.mark.parametrize("side", [ws.SHEEP, ws.WOLF])
@pytest.mark.parametrize("mode", ["net", "ideal"])
def test_filtered_counts_match_recursion(sol, rl, late, side, mode):
    _, idx_rl = rl
    total, sheep = wt.game_counts(sol, side, mode, idx_rl, min_layer=LATE)
    memo: dict = {}
    for i in np.random.default_rng(3).choice(late, 100, replace=False):
        t, s = wt.count_recursive(sol, ws.index_to_state(int(i)), side, mode, idx_rl, memo)
        assert total[i] == t and sheep[i] == s
    if mode == "ideal" and side == ws.SHEEP:
        # owce grające optymalnie wygrywają wszystkie partie z pozycji wygranych dla owiec
        won = late[(late % 2 == ws.SHEEP) & (sol.value[late] == 1)]
        assert np.all(sheep[won] == total[won])


def test_log_encoding_roundtrip():
    x = np.array([0.0, 1.0, 2.0, 12345.0, 5.5e32])
    q = wt.encode_log(x)
    assert q[0] == 0 and q[1] == 1
    np.testing.assert_allclose(wt.decode_log(q)[1:], x[1:], rtol=1.2e-3)
