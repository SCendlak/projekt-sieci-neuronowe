"""Hipoteza parzystości przeszukiwania (zadanie 8, A4).

W notebooku 05 sieć B_path_ft grała gorzej przy parzystej głębokości
przeszukiwania (d = 2, 4) niż przy nieparzystej (d = 1, 3). Hipoteza: przy
nieparzystym d liście drzewa (dla korzenia z owcami na ruchu) to pozycje
z wilkiem na ruchu, przy parzystym z owcami na ruchu, a sieć ocenia te dwa
rodzaje pozycji z różną dokładnością.

Sprawdzamy to na pozycjach z partii: zbieramy pozycje owiec na ruchu
(wygrane dla owiec) z partii sieci z przeszukiwaniem d = 1..4 przeciw
idealnemu losowemu wilkowi, budujemy dla nich drzewa do głębokości d
i mierzymy dokładność znaku sieci na liściach, osobno według strony na ruchu
w liściu. Dla porównania to samo dla pozycji ze zbioru testowego.

Wynik: ``data/ws_parity.json``.

    uv run python scripts/parity.py [--games 200]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from wilk import wolfsheep as ws
from wilk import ws_search as wsr
from wilk import ws_value as wv
from wilk.nn import Sequential, predict_batched
from wilk.wolfsheep_solve import DATA_DIR, load_solution

DEPTHS = (1, 2, 3, 4)


def game_roots(sol, model, games: int) -> np.ndarray:
    """Pozycje owiec na ruchu, wygrane dla owiec, z partii sieci (d = 1..4) z idealnym losowym wilkiem."""
    roots = set()
    for d in DEPTHS:
        player, wolf, starts = wsr.SearchPlayer(model, d), wv.IdealPlayer(sol, rng=100 + d), wv.all_starts()
        for g in range(games):
            s = starts[g % 8]
            while not ws.is_terminal(s):
                if s.turn == ws.SHEEP:
                    if sol.value_of(s) == 1:
                        roots.add(ws.state_index(s))
                    s = ws.apply(s, player(s))
                else:
                    s = ws.apply(s, wolf(s))
    return np.array(sorted(roots), dtype=np.int64)


def tree_levels(roots: np.ndarray, depth: int) -> list[np.ndarray]:
    """Unikalne stany nieterminalne na poziomach 1..depth drzew o korzeniach ``roots``."""
    levels, frontier = [], roots
    for _ in range(depth):
        child, valid, _, _ = wv.children(frontier)
        nodes = np.unique(child[valid])
        term, _ = wv.rule_terminal(nodes)
        frontier = nodes[~term]
        levels.append(frontier)
    return levels


def sign_acc(model, sol, idx: np.ndarray) -> float:
    pred = predict_batched(model, wv.encode_indices(idx))[:, 0]
    return float(np.mean(np.sign(pred) == sol.value[idx]))


def analyse(model, sol, roots: np.ndarray) -> dict:
    out = {"roots": int(len(roots)), "by_depth": []}
    levels = tree_levels(roots, max(DEPTHS))
    for d in DEPTHS:
        leaves = levels[d - 1]
        side = int(leaves[0] % 2) if len(leaves) else None
        ch = wsr.search_children(model, roots, d)
        out["by_depth"].append(
            {
                "depth": d,
                "leaves": int(len(leaves)),
                "leaf_side": ws.SIDE_NAMES[side] if side is not None else None,
                "leaf_sign_acc": sign_acc(model, sol, leaves),
                "keep_win_sheep": float(np.mean(sol.value[ch] == -1)),
            }
        )
    # wszystkie węzły poziomów 1..4 razem, według strony na ruchu
    nodes = np.unique(np.concatenate(levels))
    for side in (ws.WOLF, ws.SHEEP):
        sel = nodes[nodes % 2 == side]
        out[f"all_nodes_sign_acc_{ws.SIDE_NAMES[side]}"] = sign_acc(model, sol, sel)
        out[f"all_nodes_{ws.SIDE_NAMES[side]}"] = int(len(sel))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--model", default="ws_value_B_path_ft.npz")
    args = ap.parse_args()
    t0 = time.perf_counter()
    sol = load_solution()
    split = wv.load_split(sol)
    model = Sequential.from_file(DATA_DIR / args.model)
    test = split["test"]
    test_roots = test[(test % 2 == ws.SHEEP) & (sol.value[test] == 1)]
    res = {
        "model": args.model,
        "games_per_depth": args.games,
        "games": analyse(model, sol, game_roots(sol, model, args.games)),
        "test": analyse(model, sol, test_roots),
    }
    res["seconds"] = time.perf_counter() - t0
    (DATA_DIR / "ws_parity.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for src in ("games", "test"):
        r = res[src]
        print(
            f"[{src}] korzeni {r['roots']}; wszystkie węzły: wilk na ruchu {r['all_nodes_sign_acc_wilk']:.4f} "
            f"({r['all_nodes_wilk']}), owce na ruchu {r['all_nodes_sign_acc_owce']:.4f} ({r['all_nodes_owce']})"
        )
        for x in r["by_depth"]:
            print(
                f"   d={x['depth']}: liście ({x['leaf_side']} na ruchu) {x['leaves']}, "
                f"znak {x['leaf_sign_acc']:.4f}, "
                f"utrzymanie wygranej owiec {x['keep_win_sheep']:.4f}"
            )
    print(f"{res['seconds']:.0f} s")


if __name__ == "__main__":
    main()
