"""Testy TD(λ), przeszukiwania i widgetu."""

import numpy as np
import pytest

from wio import game, nets, search, td
from wio import wolfsheep as ws
from wio.solver import load_solution


@pytest.fixture(scope="module")
def sol():
    return load_solution()


def test_lambda_returns_extremes():
    values = np.array([0.3, -0.2, 0.5])
    g1 = td.lambda_returns(values, terminal_value=1, lam=1.0, gamma=0.9)
    # Monte Carlo: wynik partii z perspektywy strony na ruchu, znak zmienia się co półruch
    np.testing.assert_allclose(g1, [-(0.9**3), 0.9**2, -0.9])
    g0 = td.lambda_returns(values, terminal_value=1, lam=0.0, gamma=0.9)
    np.testing.assert_allclose(g0, [0.9 * 0.2, 0.9 * -0.5, 0.9 * -1])


def test_lambda_returns_cut():
    values = np.array([0.3, -0.2, 0.5])
    explore = np.array([False, True, False])
    greedy = np.array([0.0, 0.4, 0.0])
    g = td.lambda_returns(values, 1, lam=1.0, gamma=1.0, explore=explore, greedy=greedy)
    assert g[1] == pytest.approx(0.4)
    assert g[0] == pytest.approx(-0.4)


def test_self_play_games_are_legal():
    tr = td.TDTrainer(td.TDConfig(total_games=64, games_per_iter=32, steps_per_iter=2))
    games = td.self_play(tr.model, 8, eps=0.3, rng=np.random.default_rng(0))
    for g in games:
        states = [ws.index_to_state(int(i)) for i in g.states]
        assert ws.is_terminal(states[-1])
        assert ws.winner(states[-1]) == g.winner
        for a, b in zip(states[:-1], states[1:], strict=True):
            assert not ws.is_terminal(a)
            assert any(ws.apply(a, m) == b for m in ws.legal_moves(a))
    rec = tr.iteration()
    assert rec["games"] == 32 and np.isfinite(rec["loss"])


def test_search_depth1_equals_net(sol):
    nets.set_seed(0)
    model = nets.ValueMLP().eval()
    idx = np.random.default_rng(0).choice(game.dataset_indices(sol), 200, replace=False)
    s1, c1, v1 = search.search_scores(model, idx, 1)
    s0, c0, v0 = nets.move_scores(model, idx)
    np.testing.assert_array_equal(v1, v0)
    np.testing.assert_allclose(s1[v1], s0[v0], atol=1e-6)


def test_search_finds_forced_win(sol):
    # z głębokim przeszukiwaniem sieć bez treningu i tak widzi wygraną z reguł w 1 półruchu
    nets.set_seed(0)
    model = nets.ValueMLP().eval()
    idx = game.dataset_indices(sol)
    d1 = idx[(sol.value[idx] == 1) & (sol.depth[idx] == 1)][:50]
    ch = search.search_children(model, d1, 2)
    term, val = game.rule_terminal(ch)
    assert term.all() and (val == -1).all()


def test_widget_plays(sol):
    from wio.widget import WolfSheepGame

    nets.set_seed(0)
    g = WolfSheepGame(sol, nets.ValueMLP().eval(), human=ws.SHEEP, opponent="sieć", first="sheep")
    assert g.state.turn == ws.SHEEP
    move = ws.legal_moves(g.state)[0]
    g.click(move[0])
    g.click(move[1])
    assert g.ply >= 1 and (ws.is_terminal(g.state) or g.state.turn == ws.SHEEP)
