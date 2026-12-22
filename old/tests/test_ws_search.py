"""Testy przeszukiwania: zgodność z NetPlayer, z rekurencyjnym negamaxem, natychmiastowe wygrane."""

import numpy as np
import pytest

from wilk import wolfsheep as ws
from wilk import ws_search as wsr
from wilk import ws_value as wv


@pytest.fixture(scope="module")
def model():
    return wv.build_model(seed=3)


@pytest.fixture(scope="module")
def sample(sol):
    return np.random.default_rng(0).choice(wv.dataset_indices(sol), size=400, replace=False)


def test_depth1_equals_net_player(model, sample):
    s1, c1, v1 = wv.move_scores(model, sample)
    s2, c2, v2 = wsr.search_scores(model, sample, 1)
    np.testing.assert_array_equal(v1, v2)
    # oceny liczone innymi paczkami mogą różnić się na ostatnim bicie (inny BLAS na Windowsie i macOS)
    np.testing.assert_allclose(s1, s2, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(wv.chosen_children(model, sample), wsr.search_children(model, sample, 1))
    s = ws.index_to_state(sample[0])
    assert wsr.SearchPlayer(model, 1)(s) == wv.NetPlayer(model)(s)


def _negamax(model, s, k, depth, level):
    w = ws.winner(s)
    if w is not None:
        return (1 if w == s.turn else -1) * (1 + wsr.TERMINAL_BONUS * (depth - level))
    if k == 0:
        return float(model.predict(wv.encode(s))[0])
    return max(-_negamax(model, ws.apply(s, m), k - 1, depth, level + 1) for m in ws.legal_moves(s))


@pytest.mark.parametrize("depth", [2, 3])
def test_matches_recursive_negamax(model, sample, depth):
    roots = sample[:15]
    scores, _, valid = wsr.search_scores(model, roots, depth)
    for j, i in enumerate(roots):
        s = ws.index_to_state(i)
        rec = sorted(-_negamax(model, ws.apply(s, m), depth - 1, depth, 1) for m in ws.legal_moves(s))
        np.testing.assert_allclose(sorted(scores[j][valid[j]]), rec)


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_takes_immediate_win(model, depth):
    # Wilk na wierszu 1 z wolnym polem w wierszu 0.
    sheep = sum(1 << ws.square(*p) for p in [(3, 1), (3, 3), (3, 5), (3, 7)])
    s = ws.State(sheep, ws.square(1, 3), ws.WOLF)
    assert ws.coords(wsr.SearchPlayer(model, depth)(s)[1])[0] == 0
    # Owce zamykają wilka w rogu (7,7) jednym ruchem: owca z (5,5) na (6,6).
    sheep = sum(1 << ws.square(*p) for p in [(5, 5), (0, 0), (0, 2), (0, 4)])
    s = ws.State(sheep, ws.square(7, 7), ws.SHEEP)
    m = wsr.SearchPlayer(model, depth)(s)
    assert ws.winner(ws.apply(s, m)) == ws.SHEEP


def test_deeper_search_prefers_faster_win(model):
    # Wilk na (2,2), wolne (1,1) i (1,3): wygrywa w 3 półruchach niezależnie od sieci.
    # Przy d = 4 wygrana leży płycej niż horyzont, więc dostaje premię: ocena > 1.
    sheep = sum(1 << ws.square(*p) for p in [(5, 1), (5, 3), (5, 5), (5, 7)])
    s = ws.State(sheep, ws.square(2, 2), ws.WOLF)
    scores = wsr.SearchPlayer(model, 4).move_scores(s)
    down = [m for m in scores if ws.coords(m[1])[0] == 1]
    assert all(scores[m] > 1 for m in down)
