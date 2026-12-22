"""Testy TD(λ): λ-zwroty policzone ręcznie, self-play, checkpointy."""

import numpy as np
import pytest

from wilk import wolfsheep as ws
from wilk import ws_td as td
from wilk import ws_value as wv

# Partia s0, s1, s2, s3 (s3 końcowy, strona na ruchu w s3 przegrała: r_T = -1).
V = np.array([0.2, -0.4, 0.6])
R_T = -1.0


def test_lambda0_is_td0():
    # G_t = -V(s_{t+1}), a dla ostatniego stanu -r_T
    np.testing.assert_allclose(td.lambda_returns(V, R_T, 0.0), [0.4, -0.6, 1.0])


def test_lambda1_is_game_result_with_sign_flips():
    np.testing.assert_allclose(td.lambda_returns(V, R_T, 1.0), [1.0, -1.0, 1.0])
    # z dyskontowaniem: ±γ^(T-t)
    np.testing.assert_allclose(td.lambda_returns(V, R_T, 1.0, gamma=0.9), [0.729, -0.81, 0.9])


def test_lambda_half_by_hand():
    # G2 = 0.5*1 + 0.5*1 = 1
    # G1 = 0.5*(-0.6) + 0.5*(-1) = -0.8
    # G0 = 0.5*(0.4) + 0.5*(0.8) = 0.6
    np.testing.assert_allclose(td.lambda_returns(V, R_T, 0.5), [0.6, -0.8, 1.0])


def test_cut_after_exploratory_move():
    explore = np.array([False, True, False])
    greedy = np.array([0.0, 0.3, 0.0])
    # s1: ruch losowy, więc G1 = max_m -V(s1 ⊕ m) = 0.3, a G0 = -G1 (λ = 1)
    np.testing.assert_allclose(td.lambda_returns(V, R_T, 1.0, explore=explore, greedy=greedy), [-0.3, 0.3, 1.0])


def test_terminal_value_from_rules():
    # Wilk na wierszu 1, idzie na wiersz 0: po ruchu owce są na ruchu i przegrały.
    sheep = sum(1 << ws.square(*p) for p in [(3, 1), (3, 3), (3, 5), (3, 7)])
    start = ws.State(sheep, ws.square(1, 3), ws.WOLF)
    games = td.self_play(wv.build_model(seed=0), 1, eps=0.0, rng=np.random.default_rng(0),
                         starts=np.array([ws.state_index(start)]))
    g = games[0]
    assert len(g.states) == 2 and g.terminal_value == -1 and g.winner == ws.WOLF
    _, G = td.game_targets(wv.build_model(seed=0), games, lam=0.7, gamma=0.98, cut=True)
    np.testing.assert_allclose(G, [0.98])


def test_self_play_smoke():
    rng = np.random.default_rng(1)
    games = td.self_play(wv.build_model(seed=1), 20, eps=0.2, rng=rng)
    assert len(games) == 20
    for g in games:
        states = [ws.index_to_state(i) for i in g.states]
        for a, b in zip(states, states[1:]):
            assert b in {ws.apply(a, m) for m in ws.legal_moves(a)}
        assert ws.is_terminal(states[-1]) and not any(ws.is_terminal(s) for s in states[:-1])
        assert g.winner == ws.winner(states[-1])
        assert len(g.explore) == len(g.greedy) == len(g.states) - 1


def test_trainer_checkpoint_roundtrip(tmp_path):
    cfg = td.TDConfig(total_games=64, games_per_iter=16, steps_per_iter=3, batch_size=32, buffer_size=500, seed=3)
    tr = td.TDTrainer(cfg)
    for _ in range(2):
        info = tr.iteration()
    assert tr.games == 32 and tr.steps == 6 and tr.buf_n > 0 and np.isfinite(info["loss"])
    assert 0.02 <= tr.epsilon() <= 0.2
    path = tmp_path / "td.npz"
    tr.save(path)
    tr2 = td.TDTrainer.load(path)
    for k, v in tr.model.params().items():
        np.testing.assert_array_equal(v, tr2.model.params()[k])
    np.testing.assert_array_equal(tr.buf_idx, tr2.buf_idx)
    np.testing.assert_array_equal(tr.visited, tr2.visited)
    assert (tr2.games, tr2.steps, tr2.buf_n, tr2.opt.t) == (tr.games, tr.steps, tr.buf_n, tr.opt.t)
    # po wznowieniu trening przebiega identycznie
    tr.iteration()
    tr2.iteration()
    for k, v in tr.model.params().items():
        np.testing.assert_allclose(v, tr2.model.params()[k])
