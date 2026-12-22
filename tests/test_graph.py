"""Testy grafu gry: warstwy, agregaty (poziom A), układ punktów (B) i strategia owiec (C)."""

import numpy as np
import pytest

from wilk import wolfsheep as ws
from wilk import ws_graph as g
from wilk import ws_value as wv
from wilk.wolfsheep_solve import solve


@pytest.fixture(scope="module")
def sol():
    return solve()


@pytest.fixture(scope="module")
def agg(sol):
    return g.aggregate(sol)


def test_every_move_goes_one_layer_right(sol):
    idx = np.random.default_rng(0).choice(np.flatnonzero(sol.reachable_mask & ~sol.terminal_mask), 3000, replace=False)
    ch, valid, _, _ = wv.children(idx)
    parent_layer = np.repeat(g.layer_of(idx), valid.sum(axis=1))
    np.testing.assert_array_equal(g.layer_of(ch[valid]), parent_layer + 1)
    assert g.layer_of(np.array([ws.state_index(ws.initial_state())]))[0] == 0
    assert g.layer_of(np.array([ws.state_index(ws.initial_state(7, "sheep"))]))[0] == 1


def test_aggregate_sums_to_states_and_transitions(sol, agg):
    reach = np.flatnonzero(sol.reachable_mask)
    assert agg["states"] == len(reach) == sum(n for _, _, n in agg["nodes"])
    nt = reach[sol.depth[reach] > 0]
    _, valid, _, _ = wv.children(nt)
    assert agg["transitions"] == int(valid.sum()) == sum(n for *_, n in agg["edges"])
    # z węzła wychodzi tyle przejść, ile mają łącznie jego stany; terminalne nie mają wyjść
    for li, a, _, _ in agg["edges"]:
        assert a in (0, 1)  # krawędzie tylko ze stanów nieterminalnych
        assert li < g.N_LAYERS - 1


def test_ordered_points_and_layout(sol):
    idx, layer, offsets = g.ordered_points(sol)
    assert len(idx) == int(sol.reachable_mask.sum()) and len(np.unique(idx)) == len(idx)
    assert np.all(np.diff(layer) >= 0) and offsets[0] == 0 and offsets[-1] == len(idx)
    x, y = g.positions(offsets)
    assert np.all(np.floor(x).astype(int) == layer)
    assert y.min() > 0 and y.max() < 1
    # w każdej warstwie najpierw wygrane owiec, potem wygrane wilka
    win = g.winner_of(sol, idx)
    for li in range(g.N_LAYERS):
        w = win[offsets[li] : offsets[li + 1]]
        assert np.all(np.diff((w == ws.WOLF).astype(int)) >= 0)


@pytest.mark.parametrize("starts", ["default", "all"])
def test_strategy_subgraph_is_winning_for_sheep(sol, starts):
    st = [ws.initial_state()] if starts == "default" else wv.all_starts()
    sg = g.strategy_subgraph(sol, st)
    nodes = [ws.index_to_state(i) for i in sg["nodes"]]
    out: dict[int, list[int]] = {}
    for a, b in sg["edges"]:
        out.setdefault(a, []).append(b)
    for k, s in enumerate(nodes):
        kids = out.get(k, [])
        if ws.is_terminal(s):
            assert ws.winner(s) == ws.SHEEP and not kids
        elif s.turn == ws.SHEEP:
            # dokładnie jeden ruch owiec i jest optymalny (zachowuje wygraną)
            assert len(kids) == 1 and sol.value_of(nodes[kids[0]]) == -1
            assert sol.value_of(s) == 1
        else:
            # wilk: wszystkie legalne ruchy
            expected = sorted(ws.state_index(ws.apply(s, m)) for m in ws.legal_moves(s))
            assert sorted(sg["nodes"][j] for j in kids) == expected
            assert sol.value_of(s) == -1
    # graf jest skończony i acykliczny: każdy węzeł ma warstwę większą od rodzica
    lay = g.layer_of(np.array(sg["nodes"]))
    assert all(lay[b] == lay[a] + 1 for a, b in sg["edges"])
    y = g.layered_y(sg["nodes"], sg["edges"], iterations=1)
    assert len(y) == len(sg["nodes"]) and y.min() > 0 and y.max() < 1


# --- typy pozycji, polityki i strategie sieci -------------------------------------------


@pytest.fixture(scope="module")
def rl_model():
    from wilk.nn import Sequential
    from wilk.wolfsheep_solve import DATA_DIR

    return Sequential.from_file(DATA_DIR / "td_lam0.7_model.npz")


def test_position_types_match_definitions(sol):
    idx = np.random.default_rng(1).choice(np.flatnonzero(sol.reachable_mask), 3000, replace=False)
    types = g.position_types(sol, idx)
    for i, t in zip(idx, types, strict=True):
        s = ws.index_to_state(int(i))
        if ws.is_terminal(s):
            assert t == 0
            continue
        table = sol.move_table(s)
        n_win = sum(1 for _, v, _ in table if v == 1)
        if sol.value_of(s) == -1:
            assert t == 1 and n_win == 0
        elif n_win == len(table):
            assert t == 2
        else:
            assert t == (4 if n_win == 1 else 3)


def test_policies_match_best_moves(sol):
    idx = np.random.default_rng(2).choice(np.flatnonzero(sol.reachable_mask & ~sol.terminal_mask), 1500, replace=False)
    ch, valid, src, dst = wv.children(idx)
    opt = g.policy_optimal(sol)(idx, ch, valid, src, dst)
    one = g.policy_ideal(sol)(idx, ch, valid, src, dst)
    for r, i in enumerate(idx):
        s = ws.index_to_state(int(i))
        best = sol.best_moves(s, fastest=True)
        got = {(int(src[r, c]), int(dst[r, c])) for c in np.flatnonzero(opt[r])}
        assert got == set(best)
        (c,) = np.flatnonzero(one[r])
        assert (int(src[r, c]), int(dst[r, c])) == min(best)


def test_net_strategy_comparison(sol, rl_model):
    cmp = g.compare_with_net(sol, [ws.initial_state()], rl_model)
    st = cmp["stats"]
    nodes = cmp["nodes"]
    nf = np.array(cmp["nflags"])
    # graf idealny w porównaniu to dokładnie poziom C
    ref = g.strategy_subgraph(sol, [ws.initial_state()])
    assert {nodes[k] for k in np.flatnonzero(nf & 1)} == set(ref["nodes"])
    assert sum(1 for *_, f in cmp["edges"] if f & 1) == len(ref["edges"])
    assert st["net_same_as_ideal"] + st["net_other_but_wins"] + st["net_loses_win"] == st["net_sheep_moves"]
    assert st["common_nodes"] + st["net_only_nodes"] == st["net_nodes"] <= st["net_full_nodes"]
    out: dict[int, list] = {}
    for a, b, f in cmp["edges"]:
        if f & 2:
            out.setdefault(a, []).append((b, f))
    for a, kids in out.items():
        i = nodes[a]
        assert not nf[a] & 4  # pozycje z utraconą wygraną są liśćmi
        if i % 2 == ws.SHEEP:
            ((b, f),) = kids  # sieć gra dokładnie jeden ruch
            lost = sol.value[nodes[b]] != -1
            assert bool(f & 8) == lost
            assert bool(nf[b] & 4) == lost
        else:
            s = ws.index_to_state(i)
            assert len(kids) == len(ws.legal_moves(s))
    assert st["net_loses_win"] == sum(1 for *_, f in cmp["edges"] if f & 8)


def test_wolf_net_subgraph(sol, rl_model):
    sg = g.wolf_net_subgraph(sol, [ws.initial_state()], rl_model)
    st = sg["stats"]
    assert st["sheep_wins_everywhere"] and st["nodes"] < st["all_wolf_nodes"]
    assert st["wolf_longest_defence"] + st["wolf_faster_loss"] == st["wolf_moves"]
    out: dict[int, int] = {}
    for a, _, _ in sg["edges"]:
        out[a] = out.get(a, 0) + 1
    for a, n in out.items():
        s = ws.index_to_state(sg["nodes"][a])
        assert n == (1 if s.turn == ws.WOLF else len(sol.best_moves(s, fastest=True)))
