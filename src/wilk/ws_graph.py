"""Graf całej gry: warstwy, uporządkowanie, agregaty i podgraf strategii owiec.

Układ wspólny dla wszystkich poziomów widoku „Graf gry” w aplikacji:

* **warstwa** (oś x) to :math:`2P + s`, gdzie :math:`P` to suma wierszy owiec
  (rośnie przy każdym ruchu owiec), a :math:`s = 0`, gdy na ruchu jest wilk,
  :math:`s = 1`, gdy owce. Każdy ruch przenosi stan dokładnie o jedną warstwę
  w prawo (ruch wilka: :math:`2P \\to 2P+1`, ruch owiec: :math:`2P+1 \\to 2P+2`),
  więc graf jest acykliczny i rysuje się od lewej do prawej; warstw jest 58;
* **kolejność w warstwie** (oś y): najpierw zwycięzca przy idealnej grze
  (wygrane owiec na górze), potem wiersz wilka (od 7 do 0), potem liczba
  półruchów do końca. Dzięki temu w każdej warstwie widać pas wygranych owiec,
  pas wygranych wilka i to, jak blisko wiersza 0 jest wilk.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from . import wolfsheep as ws
from .wolfsheep_solve import Solution
from .ws_value import children, chosen_children, decode

N_LAYERS = 58
# klasy węzłów w przeglądzie (poziom A)
CLASS_NAMES = ["wygrywają owce", "wygrywa wilk", "koniec: wygrały owce", "koniec: wygrał wilk"]


def layer_of(idx: np.ndarray) -> np.ndarray:
    """Warstwa stanu: 2 · (suma wierszy owiec) + (1, gdy na ruchu owce)."""
    k, _, turn = decode(idx)
    return 2 * ws.COMB_PROGRESS[k] + (turn == ws.SHEEP)


def winner_of(sol: Solution, idx: np.ndarray) -> np.ndarray:
    _, _, turn = decode(idx)
    return np.where(sol.value[idx] == 1, turn, 1 - turn)


def ordered_points(sol: Solution) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Osiągalne stany w kolejności rysowania.

    Returns:
        ``(idx, layer, offsets)``: indeksy stanów posortowane po warstwie, potem
        zwycięzcy (owce najpierw), wierszu wilka (malejąco) i głębokości;
        warstwa każdego punktu; ``offsets[l]`` to pozycja pierwszego punktu
        warstwy ``l`` (długość ``N_LAYERS + 1``).
    """
    idx = np.flatnonzero(sol.reachable_mask)
    layer = layer_of(idx)
    _, wolf, _ = decode(idx)
    win = winner_of(sol, idx)
    order = np.lexsort((sol.depth[idx], -(wolf // 4), win != ws.SHEEP, layer))
    idx, layer = idx[order], layer[order]
    offsets = np.searchsorted(layer, np.arange(N_LAYERS + 1))
    return idx, layer, offsets


def band_layout(count: int) -> tuple[int, int]:
    """Siatka punktów w pasie warstwy: (kolumny, wiersze); kolejność wierszami z góry."""
    cols = max(1, int(np.ceil(np.sqrt(count) * 0.35)))
    return cols, max(1, int(np.ceil(count / cols)))


def band_height(count: int, max_count: int) -> float:
    """Wysokość pasa warstwy: proporcjonalna do pierwiastka z liczby stanów (min. 0,06)."""
    return max(0.06, float(np.sqrt(count / max_count)))


def positions(offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Współrzędne punktów (x w jednostkach warstw, y od 0 u góry do 1 u dołu); to samo liczy JS.

    Pas warstwy ma szerokość 0,8 i wysokość ``band_height``, jest wyśrodkowany w pionie,
    a punkty wypełniają go wierszami od góry w kolejności z ``ordered_points``.
    """
    counts = np.diff(offsets)
    max_count = int(counts.max())
    xs, ys = [], []
    for li in range(N_LAYERS):
        n = int(counts[li])
        if not n:
            continue
        cols, rows = band_layout(n)
        h = band_height(n, max_count)
        r = np.arange(n)
        xs.append(li + 0.1 + ((r % cols) + 0.5) / cols * 0.8)
        ys.append(0.5 - h / 2 + h * ((r // cols) + 0.5) / rows)
    return np.concatenate(xs), np.concatenate(ys)


def point_class(sol: Solution, idx: np.ndarray) -> np.ndarray:
    """Klasa punktu: 0 i 1 nieterminalne (wygrywają owce / wilk), 2 i 3 końcowe (wygrały owce / wilk)."""
    win = winner_of(sol, idx)
    term = sol.depth[idx] == 0
    return (win == ws.WOLF).astype(np.int64) + 2 * term


def aggregate(sol: Solution) -> dict:
    """Przegląd (poziom A): kubełki warstwa × klasa i przejścia między nimi.

    Returns:
        ``{"nodes": [[warstwa, klasa, liczba stanów], ...],
        "edges": [[warstwa, klasa_z, klasa_do, liczba przejść], ...],
        "states": ..., "transitions": ...}``; krawędź prowadzi z warstwy ``l`` do ``l + 1``.
    """
    idx = np.flatnonzero(sol.reachable_mask)
    layer = layer_of(idx)
    cls = point_class(sol, idx)
    node_counts = np.zeros((N_LAYERS, 4), dtype=np.int64)
    np.add.at(node_counts, (layer, cls), 1)
    nt = idx[sol.depth[idx] > 0]
    ch, valid, _, _ = children(nt)
    src = np.repeat(nt, valid.sum(axis=1))
    dst = ch[valid]
    edge_counts = np.zeros((N_LAYERS, 4, 4), dtype=np.int64)
    np.add.at(edge_counts, (layer_of(src), point_class(sol, src), point_class(sol, dst)), 1)
    nodes = [
        [int(li), int(c), int(node_counts[li, c])] for li in range(N_LAYERS) for c in range(4) if node_counts[li, c]
    ]
    edges = [
        [int(li), int(a), int(b), int(edge_counts[li, a, b])]
        for li in range(N_LAYERS)
        for a in range(4)
        for b in range(4)
        if edge_counts[li, a, b]
    ]
    return {"nodes": nodes, "edges": edges, "states": int(len(idx)), "transitions": int(valid.sum())}


# ---------------------------------------------------------------------------
# Typy pozycji
# ---------------------------------------------------------------------------

#: typy pozycji (kod = pozycja na liście); „decyzyjne” w sensie szerokim to kody 3 i 4
TYPE_NAMES = ["koniec gry", "przegrana", "pewna", "decyzyjna", "krytyczna"]
TYPE_TEXT = [
    "gra się skończyła",
    "strona na ruchu przegrywa niezależnie od ruchu",
    "strona na ruchu wygrywa i każdy jej ruch zachowuje wygraną",
    "strona na ruchu wygrywa, kilka ruchów zachowuje wygraną, ale co najmniej jeden ją traci",
    "strona na ruchu wygrywa, ale dokładnie jeden ruch zachowuje wygraną (wąskie gardło)",
]


def position_types(sol: Solution, idx: np.ndarray, chunk: int = 400_000) -> np.ndarray:
    """Typ pozycji (kod z ``TYPE_NAMES``) według wyniku idealnej gry i liczby ruchów wygrywających.

    Ruch wygrywa, gdy dziecko jest przegrane dla strony, która w nim jest na ruchu.
    Krytyczna: wygrana, co najmniej dwa ruchy, dokładnie jeden wygrywa. Decyzyjna:
    wygrana, co najmniej jeden ruch przegrywa, wygrywających więcej niż jeden.
    """
    out = np.zeros(len(idx), dtype=np.int8)
    for s in range(0, len(idx), chunk):
        part = idx[s : s + chunk]
        ch, valid, _, _ = children(part)
        n_moves = valid.sum(axis=1)
        n_win = (valid & (sol.value[ch] == -1)).sum(axis=1)
        term = sol.depth[part] == 0
        won = (sol.value[part] == 1) & ~term
        t = np.where(term, 0, np.where(won, 2, 1))
        t = np.where(won & (n_win < n_moves), 3, t)
        t = np.where(won & (n_win < n_moves) & (n_win == 1), 4, t)
        out[s : s + chunk] = t
    return out


# ---------------------------------------------------------------------------
# Podgrafy strategii
# ---------------------------------------------------------------------------

# Polityka: (stany, dzieci, legalne, skąd, dokąd) -> maska ruchów, którymi idziemy dalej
Policy = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def policy_all(_sol: Solution | None = None) -> Policy:
    """Wszystkie legalne ruchy."""
    return lambda idx, ch, valid, src, dst: valid


def policy_optimal(sol: Solution) -> Policy:
    """Wszystkie ruchy z ``Solution.best_moves(fastest=True)`` (najszybsza wygrana albo najdłuższa obrona)."""

    def pol(idx, ch, valid, src, dst):
        win = valid & (sol.value[ch] == -1)
        any_win = win.any(axis=1)
        ok = np.where(any_win[:, None], win, valid)
        d = sol.depth[ch].astype(np.int64)
        lo = np.where(ok, d, 10**6).min(axis=1)
        hi = np.where(ok, d, -1).max(axis=1)
        return ok & (d == np.where(any_win, lo, hi)[:, None])

    return pol


def policy_ideal(sol: Solution) -> Policy:
    """Jeden ustalony ruch optymalny: ``min(best_moves(fastest=True))`` (jak ``Solution.ideal_game``)."""
    opt = policy_optimal(sol)

    def pol(idx, ch, valid, src, dst):
        key = np.where(opt(idx, ch, valid, src, dst), src * 64 + dst, 10**6)
        out = np.zeros_like(valid)
        out[np.arange(len(idx)), key.argmin(axis=1)] = True
        return out

    return pol


def policy_net(model) -> Policy:
    """Ruch wybrany przez sieć wartości bez przeszukiwania (argmax −V(dziecko), jak ``NetPlayer`` z d = 1)."""

    def pol(idx, ch, valid, src, dst):
        chosen = chosen_children(model, idx)
        return valid & (ch == chosen[:, None])

    return pol


def policy_subgraph(
    sol: Solution,
    starts: list[ws.State],
    sheep: Policy,
    wolf: Policy,
    expand: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict:
    """Podgraf osiągalny od ``starts``, gdy owce grają według ``sheep``, a wilk według ``wolf``.

    Graf jest acykliczny (każdy ruch to warstwa dalej), więc wystarczy przejść go
    frontami. ``expand`` (opcjonalnie) mówi, które węzły rozwijać; pozostałe zostają
    liśćmi (np. pozycje, w których sieć straciła już wygraną).

    Returns:
        ``{"nodes": [indeksy stanów], "edges": [[i, j], ...] (pozycje w nodes),
        "moves": [[skąd, dokąd], ...]}``.
    """
    pos: dict[int, int] = {}
    order: list[int] = []
    edges: list[list[int]] = []
    moves: list[list[int]] = []
    front = []
    for s in starts:
        i = ws.state_index(s)
        if i not in pos:
            pos[i] = len(order)
            order.append(i)
            front.append(i)
    frontier = np.array(front, dtype=np.int64)
    while len(frontier):
        nt = frontier[sol.depth[frontier] > 0]
        if expand is not None:
            nt = nt[expand(nt)]
        if not len(nt):
            break
        ch, valid, src, dst = children(nt)
        follow = np.zeros_like(valid)
        sh = nt % 2 == ws.SHEEP
        for m, pol in ((sh, sheep), (~sh, wolf)):
            if m.any():
                follow[m] = pol(nt[m], ch[m], valid[m], src[m], dst[m]) & valid[m]
        nxt = []
        for r, c in zip(*np.nonzero(follow), strict=True):
            a, b = int(nt[r]), int(ch[r, c])
            if b not in pos:
                pos[b] = len(order)
                order.append(b)
                nxt.append(b)
            edges.append([pos[a], pos[b]])
            moves.append([int(src[r, c]), int(dst[r, c])])
        frontier = np.array(nxt, dtype=np.int64)
    return {"nodes": order, "edges": edges, "moves": moves}


def strategy_subgraph(sol: Solution, starts: list[ws.State]) -> dict:
    """Poziom C: strategia owiec przeciw każdej grze wilka.

    Owce grają jeden ustalony ruch optymalny (najszybsza wygrana, przy kilku
    takich ruchach najmniejszy), wilk odpowiada **wszystkimi** legalnymi ruchami.
    Powstaje skończony graf (DAG), w którym każda ścieżka kończy się wygraną
    owiec: to pełna strategia wygrywająca owiec dla podanych startów.
    """
    return policy_subgraph(sol, starts, policy_ideal(sol), policy_all())


def compare_with_net(sol: Solution, starts: list[ws.State], model) -> dict:
    """Strategia idealnych owiec (poziom C) i strategia sieci za owce w jednym grafie.

    Sieć gra za owce (d = 1), wilk wszystkimi ruchami; graf sieci jest ucięty w
    pozycjach, w których owce straciły już wygraną (dalej wygrywa wilk). Węzły
    mają flagi 1 (w grafie idealnym), 2 (w grafie sieci), 4 (sieć straciła tu
    wygraną: od tej pozycji wygrywa wilk). Krawędzie ``[a, b, flagi]``: 1 idealna,
    2 sieci, 4 ruch sieci inny niż idealny, ale wygrywający, 8 ruch sieci tracący wygraną.

    Returns:
        ``{"nodes", "nflags", "edges", "stats", "full": {"nodes", "edges"}}``; ``full``
        to rozmiar grafu sieci bez ucinania.
    """
    ideal = strategy_subgraph(sol, starts)

    def sheep_still_wins(idx):
        turn = idx % 2
        return np.where(turn == ws.SHEEP, sol.value[idx] == 1, sol.value[idx] == -1)

    net = policy_subgraph(sol, starts, policy_net(model), policy_all(), expand=sheep_still_wins)
    full = policy_subgraph(sol, starts, policy_net(model), policy_all())
    order = list(ideal["nodes"])
    pos = {i: k for k, i in enumerate(order)}
    for i in net["nodes"]:
        if i not in pos:
            pos[i] = len(order)
            order.append(i)
    nflags = np.zeros(len(order), dtype=np.int64)
    nflags[[pos[i] for i in ideal["nodes"]]] |= 1
    nflags[[pos[i] for i in net["nodes"]]] |= 2
    arr = np.array(order, dtype=np.int64)
    nflags[~sheep_still_wins(arr) & (nflags & 2 > 0)] |= 4
    ideal_move = {}
    eflags: dict[tuple[int, int], int] = {}
    for a, b in ideal["edges"]:
        ia, ib = ideal["nodes"][a], ideal["nodes"][b]
        eflags[(pos[ia], pos[ib])] = 1
        if ia % 2 == ws.SHEEP:
            ideal_move[ia] = ib
    pol_ideal = policy_ideal(sol)
    for a, b in net["edges"]:
        ia, ib = net["nodes"][a], net["nodes"][b]
        f = eflags.get((pos[ia], pos[ib]), 0) | 2
        if ia % 2 == ws.SHEEP:
            if ia not in ideal_move:
                ch, valid, src, dst = children(np.array([ia]))
                ideal_move[ia] = int(ch[0][pol_ideal(np.array([ia]), ch, valid, src, dst)[0]][0])
            if sol.value[ib] != -1:
                f |= 8
            elif ideal_move[ia] != ib:
                f |= 4
        eflags[(pos[ia], pos[ib])] = f
    edges = [[a, b, f] for (a, b), f in eflags.items()]
    sheep_net = [f for (a, _), f in eflags.items() if f & 2 and order[a] % 2 == ws.SHEEP]
    stats = {
        "ideal_nodes": len(ideal["nodes"]),
        "ideal_edges": len(ideal["edges"]),
        "net_nodes": len(net["nodes"]),
        "net_edges": len(net["edges"]),
        "net_full_nodes": len(full["nodes"]),
        "net_full_edges": len(full["edges"]),
        "common_nodes": int(((nflags & 3) == 3).sum()),
        "net_only_nodes": int(((nflags & 3) == 2).sum()),
        "ideal_only_nodes": int(((nflags & 3) == 1).sum()),
        "net_sheep_moves": len(sheep_net),
        "net_same_as_ideal": sum(1 for f in sheep_net if not f & 12),
        "net_other_but_wins": sum(1 for f in sheep_net if f & 4),
        "net_loses_win": sum(1 for f in sheep_net if f & 8),
        "net_lost_positions": int((nflags & 4 > 0).sum()),
    }
    return {"nodes": order, "nflags": nflags.tolist(), "edges": edges, "stats": stats}


def wolf_net_subgraph(sol: Solution, starts: list[ws.State], model) -> dict:
    """Sieć gra za wilka (d = 1), owce wszystkimi ruchami optymalnymi (``best_moves(fastest=True)``).

    Wilk przegrywa z każdego startu, więc miarą jakości jest obrona: krawędź wilka
    ma flagę 16, gdy sieć wybiera ruch najdłużej odwlekający przegraną, i 32, gdy
    przegrywa szybciej, niż musi. Dla porównania ``stats["all_wolf_nodes"]`` to
    rozmiar grafu, w którym wilk gra wszystkimi ruchami.
    """
    sg = policy_subgraph(sol, starts, policy_optimal(sol), policy_net(model))
    allw = policy_subgraph(sol, starts, policy_optimal(sol), policy_all())
    nodes = sg["nodes"]
    arr = np.array(nodes, dtype=np.int64)
    best = policy_optimal(sol)
    edges = []
    good = bad = 0
    for a, b in sg["edges"]:
        ia, ib = nodes[a], nodes[b]
        f = 2
        if ia % 2 == ws.WOLF:
            ch, valid, src, dst = children(np.array([ia]))
            ok = set(ch[0][best(np.array([ia]), ch, valid, src, dst)[0]].tolist())
            if ib in ok:
                f |= 16
                good += 1
            else:
                f |= 32
                bad += 1
        edges.append([a, b, f])
    stats = {
        "nodes": len(nodes),
        "edges": len(edges),
        "all_wolf_nodes": len(allw["nodes"]),
        "all_wolf_edges": len(allw["edges"]),
        "wolf_moves": good + bad,
        "wolf_longest_defence": good,
        "wolf_faster_loss": bad,
        "sheep_wins_everywhere": bool(np.all(winner_of(sol, arr[sol.depth[arr] == 0]) == ws.SHEEP)),
    }
    return {"nodes": nodes, "nflags": [2] * len(nodes), "edges": edges, "stats": stats}


def layered_y(nodes: list[int], edges: list[list[int]], iterations: int = 4) -> np.ndarray:
    """Pozycje pionowe węzłów w grafie warstwowym (od 0 do 1), heurystyką barycentrum.

    Warstwa węzła to ``layer_of``; w każdej warstwie węzły są ustawiane według
    średniej pozycji sąsiadów z warstwy poprzedniej (i następnej przy przejściu
    w tył), co zmniejsza liczbę przecięć krawędzi.
    """
    lay = layer_of(np.array(nodes, dtype=np.int64))
    n = len(nodes)
    parents: list[list[int]] = [[] for _ in range(n)]
    kids: list[list[int]] = [[] for _ in range(n)]
    for a, b, *_ in edges:
        parents[b].append(a)
        kids[a].append(b)
    by_layer = {int(li): [i for i in range(n) if lay[i] == li] for li in np.unique(lay)}
    y = np.zeros(n)
    for ids in by_layer.values():
        for k, i in enumerate(ids):
            y[i] = (k + 0.5) / len(ids)
    layers = sorted(by_layer)
    for it in range(iterations):
        for li in layers if it % 2 == 0 else layers[::-1]:
            ids = by_layer[li]
            nb = parents if it % 2 == 0 else kids
            key = {i: (np.mean([y[j] for j in nb[i]]) if nb[i] else y[i]) for i in ids}
            ids.sort(key=lambda i: key[i])
            for k, i in enumerate(ids):
                y[i] = (k + 0.5) / len(ids)
    return y
