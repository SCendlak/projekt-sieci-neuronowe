"""Testy wilka i owiec: reguły, indeksowanie, rozwiązanie (solver liczy się < 1 s)."""

import numpy as np
import pytest

from wilk import wolfsheep as ws
from wilk import wolfsheep_solve as wss


@pytest.fixture(scope="module")
def sol():
    return wss.solve()


def S(row, col):
    return ws.square(row, col)


def state(sheep, wolf, turn):
    """Stan z listy pól owiec ``[(w, k), ...]`` i pola wilka ``(w, k)``."""
    return ws.State(sum(1 << S(*p) for p in sheep), S(*wolf), turn)


# --- pola -----------------------------------------------------------------


def test_square_numbering():
    for sq in range(32):
        r, c = ws.coords(sq)
        assert (r + c) % 2 == 0 and ws.square(r, c) == sq
    assert ws.coords(0) == (0, 0) and ws.coords(31) == (7, 7) and ws.coords(28) == (7, 1)
    with pytest.raises(ValueError):
        ws.square(0, 1)  # jasne pole


def test_neighbour_tables_at_edges():
    def nb(table, sq):
        return {ws.coords(int(t)) for t in table[sq] if t >= 0}

    assert nb(ws.SHEEP_NB, S(0, 0)) == {(1, 1)}
    assert nb(ws.SHEEP_NB, S(1, 7)) == {(2, 6)}
    assert nb(ws.SHEEP_NB, S(2, 4)) == {(3, 3), (3, 5)}
    assert nb(ws.SHEEP_NB, S(7, 3)) == set()
    assert nb(ws.WOLF_NB, S(7, 7)) == {(6, 6)}
    assert nb(ws.WOLF_NB, S(0, 0)) == {(1, 1)}
    assert nb(ws.WOLF_NB, S(4, 0)) == {(5, 1), (3, 1)}
    assert nb(ws.WOLF_NB, S(4, 4)) == {(5, 3), (5, 5), (3, 3), (3, 5)}


# --- reguły ---------------------------------------------------------------


def test_initial_state():
    s = ws.initial_state()
    assert ws.sheep_squares(s.sheep) == [0, 1, 2, 3]
    assert ws.coords(s.wolf) == (7, 7) and s.turn == ws.WOLF
    assert ws.initial_state(1, "sheep") == ws.State(s.sheep, S(7, 1), ws.SHEEP)
    with pytest.raises(ValueError):
        ws.initial_state(2)
    assert len(ws.legal_moves(ws.initial_state(7, "sheep"))) == 7  # owca z (0,0) ma jeden ruch


def test_blocking():
    # Wilk w rogu (7,7) z owcą na (6,6): brak ruchu, wygrywają owce.
    s = state([(6, 6), (0, 0), (0, 2), (0, 4)], (7, 7), ws.WOLF)
    assert ws.legal_moves(s) == [] and ws.winner(s) == ws.SHEEP
    # Owca nie wchodzi na wilka ani na inną owcę.
    s = state([(2, 2), (1, 1), (1, 3), (0, 6)], (3, 3), ws.SHEEP)
    moves = {(ws.coords(a), ws.coords(b)) for a, b in ws.legal_moves(s)}
    assert ((2, 2), (3, 3)) not in moves  # wilk
    assert ((1, 1), (2, 2)) not in moves and ((1, 3), (2, 2)) not in moves  # owca
    assert ((2, 2), (3, 1)) in moves and ((1, 3), (2, 4)) in moves
    # Wilk nie wchodzi na owcę.
    s = state([(2, 2), (2, 4), (0, 0), (0, 6)], (3, 3), ws.WOLF)
    assert {ws.coords(b) for _, b in ws.legal_moves(s)} == {(4, 2), (4, 4)}


def test_end_conditions():
    # Wilk na wierszu 0 wygrywa, niezależnie od tego, kto jest na ruchu.
    for turn in (ws.WOLF, ws.SHEEP):
        s = state([(2, 2), (2, 4), (3, 1), (3, 5)], (0, 0), turn)
        assert ws.winner(s) == ws.WOLF and ws.legal_moves(s) == []
    # Wilk zablokowany przez cztery owce.
    s = state([(5, 3), (5, 5), (3, 3), (3, 5)], (4, 4), ws.WOLF)
    assert ws.winner(s) == ws.SHEEP
    # Owce bez ruchu przegrywają.
    s = state([(7, 1), (7, 3), (6, 0), (0, 0)], (1, 1), ws.SHEEP)
    assert ws.legal_moves(s) == [] and ws.winner(s) == ws.WOLF
    # Gra trwa.
    assert ws.winner(ws.initial_state()) is None


def test_apply():
    s = ws.initial_state(7, "sheep")
    s2 = ws.apply(s, (S(0, 0), S(1, 1)))
    assert s2.turn == ws.WOLF and ws.sheep_squares(s2.sheep) == [1, 2, 3, S(1, 1)]
    assert ws.sheep_progress(s2.sheep) == 1
    s3 = ws.apply(s2, (S(7, 7), S(6, 6)))
    assert s3 == ws.State(s2.sheep, S(6, 6), ws.SHEEP)


def test_to_board_and_render():
    b = ws.to_board(ws.initial_state())
    assert b.shape == (8, 8)
    assert (b == ws.SHEEP_PIECE).sum() == 4 and b[7, 7] == ws.WOLF_PIECE
    assert (b == ws.LIGHT).sum() == 32 and b[0, 1] == ws.LIGHT
    assert "W" in ws.render(ws.initial_state())


# --- indeksowanie ---------------------------------------------------------


def test_comb_tables():
    assert ws.N_COMB == 35960 and ws.N_STATES == 2_301_440
    np.testing.assert_array_equal(ws.comb_index_from_positions(ws.COMB_POS), np.arange(ws.N_COMB))
    assert len(np.unique(ws.COMB_MASK)) == ws.N_COMB
    assert ws.comb_index(ws.START_SHEEP) == 0


def test_index_bijection_sample():
    rng = np.random.default_rng(0)
    for i in rng.integers(0, ws.N_STATES, size=3000):
        s = ws.index_to_state(i)
        assert ws.state_index(s) == i
    for _ in range(3000):
        sheep = rng.choice(32, size=4, replace=False)
        s = ws.State(int(sum(1 << int(x) for x in sheep)), int(rng.integers(32)), int(rng.integers(2)))
        assert ws.index_to_state(ws.state_index(s)) == s


# --- rozwiązanie ----------------------------------------------------------


def test_solution_consistency_sample(sol):
    rng = np.random.default_rng(1)
    candidates = np.flatnonzero(sol.possible)
    for i in rng.choice(candidates, size=4000, replace=False):
        s = ws.index_to_state(i)
        v, d = int(sol.value[i]), int(sol.depth[i])
        w = ws.winner(s)
        if w is not None:
            assert (v, d) == (1 if w == s.turn else -1, 0)
            continue
        kids = [
            (int(sol.value[j]), int(sol.depth[j])) for j in (ws.state_index(ws.apply(s, m)) for m in ws.legal_moves(s))
        ]
        assert v == max(-kv for kv, _ in kids)
        if v == 1:
            assert d == 1 + min(kd for kv, kd in kids if kv == -1)
        else:
            assert d == 1 + max(kd for _, kd in kids)


def test_impossible_states_marked(sol):
    s = ws.State(ws.START_SHEEP, 0, ws.WOLF)  # wilk na polu owcy
    assert sol.value_of(s) == 0 and not sol.reachable(s)
    assert sol.possible.sum() == 32 * ws.N_COMB * 2 - 4 * ws.N_COMB * 2


@pytest.mark.parametrize("first", ["wolf", "sheep"])
@pytest.mark.parametrize("col", ws.WOLF_START_COLUMNS)
def test_sheep_win_from_every_start(sol, col, first):
    s = ws.initial_state(col, first)
    assert sol.reachable(s)
    v = sol.value_of(s)
    sheep_value = v if s.turn == ws.SHEEP else -v
    assert sheep_value == 1


def test_best_moves_and_ideal_game(sol):
    s = ws.initial_state()
    allm = sol.best_moves(s)
    fast = sol.best_moves(s, fastest=True)
    assert fast and fast <= allm <= set(ws.legal_moves(s))
    game = sol.ideal_game(s)
    assert len(game) - 1 == sol.depth_of(s)
    assert ws.winner(game[-1]) == ws.SHEEP
    assert all(sol.reachable(g) for g in game)
    assert wss.best_moves(s, solution=sol) == allm


def test_reachable_closed_under_moves(sol):
    rng = np.random.default_rng(2)
    reach = np.flatnonzero(sol.reachable_mask & ~sol.terminal_mask)
    for i in rng.choice(reach, size=1000, replace=False):
        s = ws.index_to_state(i)
        for m in ws.legal_moves(s):
            child = ws.state_index(ws.apply(s, m))
            assert sol.reach[child] & sol.reach[i] == sol.reach[i]


def test_save_and_load(sol, tmp_path):
    path = tmp_path / "wo.npz"
    sol.save(path)
    loaded = wss.load_solution(path)
    for name in ("value", "depth", "reach"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(sol, name))
    assert loaded.value.dtype == np.int8 and loaded.depth.dtype == np.int16
