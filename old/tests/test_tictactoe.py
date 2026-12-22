"""Testy kółka i krzyżyka: reguły, minimax, kodowanie, mały trening, widget."""

import numpy as np
import pytest

from wilk import tictactoe as ttt
from wilk import ttt_value as tv


@pytest.fixture(scope="module")
def solution():
    return ttt.solve()


def board(s: str) -> ttt.Board:
    """Plansza z napisu 9 znaków, np. ``"XXX.O.O.."``."""
    return tuple({"X": ttt.X, "O": ttt.O, ".": ttt.EMPTY}[c] for c in s)


@pytest.mark.parametrize("line", ttt.LINES)
@pytest.mark.parametrize("sym", [ttt.X, ttt.O])
def test_winner_lines(line, sym):
    b = [ttt.EMPTY] * 9
    for i in line:
        b[i] = sym
    assert ttt.winner(tuple(b)) == sym


def test_winner_draw_and_ongoing():
    assert ttt.winner(board("XOXXOOOXX")) == 0
    assert ttt.winner(board("XO.......")) is None
    assert ttt.winner(ttt.INITIAL[0]) is None


def test_apply_and_legal_moves():
    s = ttt.apply(ttt.INITIAL, 4)
    assert s == (board("....X...."), ttt.O)
    assert 4 not in ttt.legal_moves(s) and len(ttt.legal_moves(s)) == 8
    with pytest.raises(ValueError):
        ttt.apply(s, 4)
    assert ttt.legal_moves((board("XXXOO...."), ttt.O)) == []


def test_reachable_states_and_empty_board_value(solution):
    values, best = solution
    assert len(values) == 5478
    assert values[ttt.INITIAL] == 0
    assert best[ttt.INITIAL] == frozenset(range(9))
    assert len(best) == sum(not ttt.is_terminal(s) for s in values)


def test_minimax_finds_win_and_block(solution):
    values, best = solution
    # X na ruchu, wygrywa polem 2.
    s = (board("XX.OO...."), ttt.X)
    assert values[s] == 1 and 2 in best[s]
    # O na ruchu, musi zablokować pole 2.
    s = (board("XX..O...."), ttt.O)
    assert values[s] == 0 and best[s] == frozenset({2})


def test_encode_perspective():
    s = (board("XO..X...."), ttt.O)
    v = ttt.encode(s)
    assert v.shape == (27,)
    cells = v.reshape(9, 3)  # [moje, przeciwnika, puste]
    np.testing.assert_array_equal(cells.sum(axis=1), 1)
    np.testing.assert_array_equal(cells[1], [1, 0, 0])  # O, gracz na ruchu
    np.testing.assert_array_equal(cells[0], [0, 1, 0])  # X, przeciwnik
    np.testing.assert_array_equal(cells[2], [0, 0, 1])
    # Zamiana kolorów i gracza na ruchu daje ten sam wektor.
    mirrored = (tuple(-c for c in s[0]), -s[1])
    np.testing.assert_array_equal(ttt.encode(mirrored), v)


def test_small_training_reduces_loss(solution):
    values, _ = solution
    _, X, y = tv.make_dataset(values)
    idx = np.random.default_rng(0).choice(len(X), size=500, replace=False)
    model, history, _ = tv.train(X[idx], y[idx], epochs=20, batch_size=32, lr=0.005, seed=0)
    assert model.n_params() == 27 * 64 + 64 + 64 * 32 + 32 + 32 + 1
    assert history[-1]["loss"] < 0.5 * history[0]["loss"]


def test_net_player_takes_winning_move():
    # Sieć nieuczona: wygrywający ruch i tak musi wygrać, bo stany
    # końcowe są oceniane regułami gry, a nie siecią.
    player = tv.NetPlayer(tv.build_model(0))
    assert player((board("XX.OO...."), ttt.X)) == 2


def test_random_player_baseline(solution):
    _, best = solution
    rate = tv.random_optimal_rate(best)
    assert 0 < rate < 1
    c = tv.match(tv.random_player(0), tv.random_player(1), 50, ttt.X)
    assert sum(c.values()) == 50


def test_widget_plays_a_game():
    from wilk.ttt_widget import TicTacToeGame

    first_free = lambda s: ttt.legal_moves(s)[0]  # noqa: E731
    game = TicTacToeGame(first_free, human_side=ttt.X)
    game.cells[4].click()
    assert game.state[0][4] == ttt.X and game.state[0][0] == ttt.O
    assert game.cells[4].description == "X" and game.cells[4].disabled
    game.side.value = ttt.O  # zmiana strony: nowa gra, AI otwiera jako X
    assert game.state == (board("X........"), ttt.O)
    while game.result() is None:
        game.click(ttt.legal_moves(game.state)[-1])
    assert game.result() in {"Remis.", "Wygrałeś!", "Wygrała sieć."}
    assert all(b.disabled for b in game.cells)
