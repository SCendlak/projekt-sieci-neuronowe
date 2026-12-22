"""Testy sieci wartości wilka i owiec (bez pełnego treningu) i widgetu."""

import numpy as np
import pytest

from wilk import wolfsheep as ws
from wilk import ws_value as wv
from wilk.wolfsheep_solve import solve


@pytest.fixture(scope="module")
def sol():
    return solve()


@pytest.fixture(scope="module")
def sample(sol):
    rng = np.random.default_rng(0)
    return rng.choice(wv.dataset_indices(sol), size=2000, replace=False)


def test_encode_vectorized_matches_single(sample):
    X = wv.encode_indices(sample[:300])
    assert X.shape == (300, 65) and X.dtype == np.uint8
    for row, i in zip(X, sample[:300], strict=True):
        s = ws.index_to_state(i)
        np.testing.assert_array_equal(row, wv.encode(s))
        assert row[:32].sum() == 4 and row[32:64].sum() == 1 and row[32 + s.wolf] == 1
        assert row[64] == s.turn


def test_children_match_rules(sample):
    child, valid, src, dst = wv.children(sample)
    term, tval = wv.rule_terminal(sample)
    for j, i in enumerate(sample[:500]):
        s = ws.index_to_state(i)
        moves = sorted((int(src[j, c]), int(dst[j, c])) for c in np.flatnonzero(valid[j]))
        assert moves == sorted(ws.legal_moves(s))
        kids = sorted(int(child[j, c]) for c in np.flatnonzero(valid[j]))
        assert kids == sorted(ws.state_index(ws.apply(s, m)) for m in moves)
        assert not term[j]  # zbiór danych zawiera tylko stany nieterminalne


def test_rule_terminal_values():
    wolf_home = ws.State(ws.START_SHEEP << 8, ws.square(0, 0), ws.SHEEP)
    blocked = ws.State(sum(1 << ws.square(*p) for p in [(6, 6), (0, 0), (0, 2), (0, 4)]), ws.square(7, 7), ws.WOLF)
    term, val = wv.rule_terminal(np.array([ws.state_index(wolf_home), ws.state_index(blocked)]))
    assert term.all() and list(val) == [-1, -1]


def test_targets_and_weights(sol, sample):
    a = wv.targets(sol, sample, "A")[:, 0]
    b = wv.targets(sol, sample, "B")[:, 0]
    np.testing.assert_array_equal(np.sign(b), a)
    assert np.all((np.abs(b) >= 0.5) & (np.abs(b) <= 1.0))
    # szybsza wygrana ma większy cel
    d = sol.depth[sample]
    win = a == 1
    assert np.corrcoef(d[win], b[win])[0, 1] < 0
    w = wv.balanced_weights(sol, sample)
    assert w.mean() == pytest.approx(1.0)
    win_side = wv.winner_side(sol, sample)
    assert w[win_side == ws.WOLF].sum() == pytest.approx(w[win_side == ws.SHEEP].sum())


def test_split_is_partition(sol):
    split = wv.make_split(sol, seed=0)
    all_idx = np.concatenate(list(split.values()))
    assert len(all_idx) == len(np.unique(all_idx)) == len(wv.dataset_indices(sol))
    assert abs(len(split["train"]) / len(all_idx) - 0.8) < 1e-3


def test_net_player_takes_immediate_win():
    # Wilk na wierszu 1 z wolnym polem w wierszu 0: wygrana wynika z reguł, nie z sieci.
    sheep = sum(1 << ws.square(*p) for p in [(3, 1), (3, 3), (3, 5), (3, 7)])
    s = ws.State(sheep, ws.square(1, 3), ws.WOLF)
    player = wv.NetPlayer(wv.build_model(seed=0))
    assert ws.coords(player(s)[1])[0] == 0
    assert set(player.move_scores(s)) == set(ws.legal_moves(s))


def test_metrics_shapes(sol, sample):
    m = wv.position_metrics(wv.build_model(seed=0), sol, sample[:500])
    for k in ("sign_acc_balanced", "keep_win_wolf", "keep_win_sheep"):
        assert 0.0 <= m[k] <= 1.0
    r = wv.random_position_metrics(sol, sample)
    assert 0 < r["keep_win_sheep"] < r["keep_win_wolf"] <= 1


def test_ideal_players_and_match(sol):
    r = wv.match(wv.IdealPlayer(sol, rng=0), wv.IdealPlayer(sol, rng=1), 16)
    assert r["sheep_wins"] == 16
    r = wv.match(wv.IdealPlayer(sol), wv.RandomPlayer(0), 8)
    assert r["wolf_wins"] == 8
    noisy = wv.NoisyPlayer(wv.IdealPlayer(sol), eps=1.0, rng=0)
    assert noisy(ws.initial_state(7, "sheep")) in ws.legal_moves(ws.initial_state(7, "sheep"))


# --- widget ---------------------------------------------------------------


def _click_move(game, m):
    game.cells[m[0]].click()
    game.cells[m[1]].click()


def test_widget_ideal_human_wins_without_mistakes(sol):
    from wilk.ws_widget import TARGET, WolfSheepGame

    game = WolfSheepGame(sol, wv.build_model(seed=0), human=ws.SHEEP, first="wolf", opponent="idealny")
    assert game.state.turn == ws.SHEEP and game.ply == 1  # wilk już się ruszył
    game.show_eval.value = True
    assert "solver" in game.eval_box.value
    m = wv.IdealPlayer(sol)(game.state)
    game.cells[m[0]].click()
    assert game.selected == m[0] and game.cells[m[1]].style.button_color == TARGET
    game.cells[m[1]].click()
    assert game.state.turn == ws.SHEEP and game.ply == 3  # ruch człowieka i odpowiedź AI
    while game.result() is None:
        _click_move(game, wv.IdealPlayer(sol)(game.state))
    assert game.result() == "Wygrałeś!" and game.mistakes == []
    assert all(b.disabled for b in game.cells.values())


def test_widget_records_mistake(sol):
    from wilk.ws_widget import WolfSheepGame

    game = WolfSheepGame(sol, None, human=ws.SHEEP, first="sheep", opponent="idealny")
    game.show_eval.value = True
    blundered = False
    while game.result() is None:
        table = sol.move_table(game.state)
        losing = [m for m, val, _ in table if val == -1]
        if not blundered and losing and sol.value_of(game.state) == 1:
            _click_move(game, losing[0])
            blundered = True
        else:
            _click_move(game, table[0][0])
    assert blundered and len(game.mistakes) >= 1
    assert game.result() == "Przegrałeś."
    assert "Twoje błędy" in game.eval_box.value


def test_widget_settings_restart_game(sol):
    from wilk.ws_widget import WolfSheepGame

    game = WolfSheepGame(sol, wv.build_model(seed=0), human=ws.WOLF, first="wolf", opponent="sieć")
    assert game.state == ws.initial_state(7, "wolf")
    game.start_col.value = 3
    assert game.state == ws.initial_state(3, "wolf")
    game.first.value = "sheep"  # owce (sieć) zaczynają i od razu robią ruch
    assert game.state.turn == ws.WOLF and game.ply == 1
    rng = np.random.default_rng(0)
    while game.result() is None:
        moves = ws.legal_moves(game.state)
        _click_move(game, moves[rng.integers(len(moves))])
    assert game.result() in {"Wygrałeś!", "Przegrałeś."}


def test_decision_mask_covers_correct_sheep_play(sol):
    mask = wv.decision_mask(sol)
    # Partia: owce idealne, wilk losowy. Każda pozycja owiec na ruchu jest decyzyjna,
    # a razem z nią wszystkie jej dzieci.
    for seed in range(3):
        _, game = wv.play(wv.RandomPlayer(seed), wv.IdealPlayer(sol, rng=seed), ws.initial_state(5, "sheep"))
        for s in game:
            if s.turn == ws.SHEEP and not ws.is_terminal(s):
                assert mask[ws.state_index(s)]
                assert all(mask[ws.state_index(ws.apply(s, m))] for m in ws.legal_moves(s))
    assert not mask[ws.state_index(ws.initial_state(7, "wolf"))]  # wilk na ruchu, nie decyzja owiec
    w = wv.path_weights(sol, wv.dataset_indices(sol)[:5000], mask=mask)
    assert w.mean() == pytest.approx(1.0)


def test_widget_depth_setting(sol):
    from wilk.ws_widget import WolfSheepGame

    game = WolfSheepGame(sol, wv.build_model(seed=0), human=ws.WOLF, first="sheep", opponent="sieć", depth=3)
    assert game._search.depth == 3 and game.ply == 1
    game.depth.value = 2  # zmiana głębokości zaczyna nową grę
    assert game._search.depth == 2 and game.ply == 1
    game.show_eval.value = True
    assert "d=2" in game.eval_box.value


def test_widget_rl_opponent(sol):
    from wilk.ws_widget import WolfSheepGame

    game = WolfSheepGame(
        sol,
        wv.build_model(seed=0),
        human=ws.WOLF,
        first="sheep",
        opponent="sieć RL",
        depth=2,
        rl_model=wv.build_model(seed=5),
    )
    assert game._ai() is game._rl and game._rl.model is game.rl_model and game.ply == 1
    assert [o for _, o in game.opponent.options] == ["idealny", "sieć", "sieć RL", "losowy"]


def test_widget_from_final(sol, tmp_path):
    import json

    from wilk.ws_widget import WolfSheepGame

    wv.build_model(seed=1).save(tmp_path / "sup.npz")
    wv.build_model(seed=2).save(tmp_path / "rl.npz")
    players = {
        "zwycięzca": {"name": "RL", "kind": "RL", "file": "rl.npz", "depth": 2},
        "najlepszy nadzorowany": {"name": "S", "kind": "nadzorowany", "file": "sup.npz", "depth": 3},
        "najlepszy RL": {"name": "RL", "kind": "RL", "file": "rl.npz", "depth": 2},
    }
    (tmp_path / "final_player.json").write_text(json.dumps(players))
    game = WolfSheepGame.from_final(sol, data_dir=tmp_path, first="sheep")
    assert game.opponent.value == "sieć RL" and game.depth.value == 2 and game.ply == 1
    assert game.rl_model is not None and game.model is not None
