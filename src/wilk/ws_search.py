"""Sieć wartości + płytkie przeszukiwanie (negamax na głębokość d półruchów).

Wartość ruchu :math:`m` w korzeniu :math:`s` to :math:`-N(s \\oplus m, d - 1)`, gdzie

.. math::
    N(u, k) = \\begin{cases}
        T(u, \\ell) & u \\text{ końcowy} \\\\
        V_\\theta(u) & k = 0 \\\\
        \\max_{m'} \\bigl(-N(u \\oplus m', k - 1)\\bigr) & \\text{w przeciwnym razie}
    \\end{cases}

z perspektywy strony na ruchu w :math:`u`. Stan końcowy na głębokości
:math:`\\ell` (półruchy od korzenia) ma wartość z reguł gry powiększoną tak,
żeby wygrana bliżej korzenia była lepsza, a przegrana dalej od korzenia mniej
zła:

.. math::
    T(u, \\ell) = r(u)\\,\\bigl(1 + 0.01\\,(d - \\ell)\\bigr), \\qquad r(u) = \\pm 1.

Dla :math:`\\ell < d` moduł :math:`|T| > 1` jest większy niż każde wyjście
sieci (tanh), więc pewna wygrana z reguł wygrywa z oceną sieci. Na głębokości
:math:`\\ell = d` premii nie ma, więc dla :math:`d = 1` gracz jest dokładnie
``ws_value.NetPlayer`` (stany końcowe :math:`\\pm 1`, reszta siecią).

Drzewo budujemy wektorowo, poziom po poziomie (``ws_value.children``), bez
rekursji; wszystkie liście oceniamy jedną paczką (po usunięciu powtórzeń),
a wartości zwijamy w górę przez ``np.maximum.at``. Alfa-beta nie jest
potrzebna: rozgałęzienie to najwyżej 8 (owce) i 4 (wilk).
"""

from __future__ import annotations

import numpy as np

from . import wolfsheep as ws
from .nn import Sequential, predict_batched
from .ws_value import children, encode_indices, rule_terminal

TERMINAL_BONUS = 0.01


def _search_chunk(model: Sequential, roots: np.ndarray, depth: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    child, valid, _, _ = children(roots)
    # poziom 1: dzieci korzeni
    idx = [child[valid]]
    parent = [np.flatnonzero(valid.ravel())]  # pozycja w spłaszczonej tablicy (n, 8)
    terms = []
    for level in range(1, depth + 1):
        term, tval = rule_terminal(idx[-1])
        terms.append((term, tval))
        if level == depth:
            break
        open_pos = np.flatnonzero(~term)
        ch, v, _, _ = children(idx[-1][open_pos])
        rows = np.repeat(open_pos, v.sum(axis=1))
        idx.append(ch[v])
        parent.append(rows)

    # wartości od najgłębszego poziomu w górę
    values = None
    for level in range(depth, 0, -1):
        nodes = idx[level - 1]
        term, tval = terms[level - 1]
        val = np.empty(len(nodes))
        val[term] = tval[term] * (1.0 + TERMINAL_BONUS * (depth - level))
        open_mask = ~term
        if level == depth:
            if open_mask.any():
                uniq, inv = np.unique(nodes[open_mask], return_inverse=True)
                val[open_mask] = predict_batched(model, encode_indices(uniq))[:, 0][inv]
        else:
            agg = np.full(len(nodes), -np.inf)
            np.maximum.at(agg, parent[level], -values)
            val[open_mask] = agg[open_mask]
        values = val

    scores = np.full(child.shape, -np.inf)
    flat = scores.ravel()
    # dziecko z tą samą stroną na ruchu co rodzic (w tej grze się nie zdarza) bierzemy bez minusa
    same = (idx[0] % 2) == np.repeat(roots % 2, valid.sum(axis=1))
    flat[parent[0]] = np.where(same, values, -values)
    return scores, child, valid


def search_scores(model: Sequential, roots: np.ndarray, depth: int, max_leaves: int = 400_000
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oceny ruchów w korzeniach po przeszukaniu na głębokość ``depth`` (≥ 1).

    Returns:
        ``scores`` ``(n, 8)`` (``-inf`` dla ruchów nielegalnych), ``child``, ``valid``.
        Korzenie są dzielone na kawałki tak, żeby liczba liści była rzędu ``max_leaves``.
    """
    if depth < 1:
        raise ValueError("depth musi być ≥ 1")
    roots = np.asarray(roots, dtype=np.int64)
    chunk = max(1, int(max_leaves // 5 ** (depth - 1)))
    parts = [_search_chunk(model, roots[i : i + chunk], depth) for i in range(0, len(roots), chunk)]
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(3))


def search_children(model: Sequential, roots: np.ndarray, depth: int) -> np.ndarray:
    """Stan po ruchu wybranym przez przeszukiwanie (argmax, przy remisie pierwszy ruch)."""
    scores, child, _ = search_scores(model, roots, depth)
    return child[np.arange(len(child)), scores.argmax(axis=1)]


class SearchPlayer:
    """Gracz: sieć wartości + negamax na ``depth`` półruchów. ``depth = 1`` to ``ws_value.NetPlayer``."""

    def __init__(self, model: Sequential, depth: int = 1) -> None:
        self.model = model
        self.depth = depth
        self.cache: dict[int, dict[ws.Move, float]] = {}

    def move_scores(self, state: ws.State) -> dict[ws.Move, float]:
        i = ws.state_index(state)
        if i not in self.cache:
            root = np.array([i])
            scores, _, valid = search_scores(self.model, root, self.depth)
            _, _, src, dst = children(root)
            self.cache[i] = {(int(src[0, j]), int(dst[0, j])): float(scores[0, j]) for j in np.flatnonzero(valid[0])}
        return self.cache[i]

    def __call__(self, state: ws.State) -> ws.Move:
        scores = self.move_scores(state)
        return max(scores, key=scores.get)
