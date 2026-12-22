"""Liczby do sprawozdania z części, które nie mają własnego skryptu (ok. 20 s).

Biblioteka nn (test gradientu, XOR), kółko i krzyżyk (minimax, sieć wartości,
ocena) i statystyki rozwiązania wilka i owiec. Te same obliczenia co
w notebookach 01–03, z tymi samymi ziarnami, więc liczby są identyczne.
Wynik: ``data/basics.json``.

    uv run python scripts/basic_stats.py
"""

from __future__ import annotations

import json
import time

import numpy as np

from wilk import tictactoe as ttt
from wilk import ttt_value as tv
from wilk import wolfsheep as ws
from wilk import wolfsheep_solve as wss
from wilk.nn import (
    MSE,
    SGD,
    Adam,
    BinaryCrossEntropy,
    Dense,
    ReLU,
    Sequential,
    Sigmoid,
    Tanh,
    fit,
    gradient_check,
)
from wilk.wolfsheep_solve import DATA_DIR


def nn_stats() -> dict:
    def net(seed=1):
        rng = np.random.default_rng(seed)
        return Sequential(
            [
                Dense(3, 5, init="xavier", rng=rng),
                Tanh(),
                Dense(5, 4, init="he", rng=rng),
                ReLU(),
                Dense(4, 1, init="xavier", rng=rng),
                Sigmoid(),
            ]
        )

    rng = np.random.default_rng(42)
    X, y = rng.normal(size=(16, 3)), (rng.random((16, 1)) > 0.5).astype(float)
    out = {
        "gc_bce": max(gradient_check(net(), X, y, BinaryCrossEntropy()).values()),
        "gc_mse": max(gradient_check(net(), X, y, MSE()).values()),
    }
    good = Tanh.backward
    Tanh.backward = lambda self, grad: grad * (1.0 - self._y)
    try:
        broken = gradient_check(net(), X, y, BinaryCrossEntropy())
    finally:
        Tanh.backward = good
    out["gc_broken_first_layer"] = broken["0.W"]
    out["gc_broken_last_layer"] = broken["4.W"]

    Xx = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    yx = np.array([[0], [1], [1], [0]], dtype=float)
    for name, make in [("adam", lambda: Adam(lr=0.05)), ("sgd", lambda: SGD(lr=0.5, momentum=0.9))]:
        r = np.random.default_rng(0)
        m = Sequential([Dense(2, 8, init="xavier", rng=r), Tanh(), Dense(8, 1, init="xavier", rng=r), Sigmoid()])
        opt, loss, srng = make(), BinaryCrossEntropy(), np.random.default_rng(0)
        first = None
        t0 = time.perf_counter()
        for ep in range(1, 501):
            fit(m, Xx, yx, loss, opt, epochs=1, batch_size=4, seed=srng)
            if first is None and np.array_equal((m.predict(Xx) > 0.5).astype(float), yx):
                first = ep
        out[f"xor_{name}_first_epoch"] = first
        out[f"xor_{name}_ms_500"] = 1000 * (time.perf_counter() - t0)
        out[f"xor_{name}_loss"] = loss.value(m.predict(Xx), yx)
    return out


def ttt_stats() -> dict:
    t0 = time.perf_counter()
    values, best = ttt.solve()
    out = {
        "solve_ms": 1000 * (time.perf_counter() - t0),
        "states": len(values),
        "terminal": sum(ttt.is_terminal(s) for s in values),
        "nonterminal": len(best),
        "empty_value": values[ttt.INITIAL],
    }
    states, X, y = tv.make_dataset(values)
    tr, va = tv.split(len(X), 0.2, 0)
    m, h, sec = tv.train(X[tr], y[tr], X[va], y[va], epochs=300, seed=0)
    out.update(
        split_seconds=sec,
        train_mse=h[-1]["loss"],
        val_mse=h[-1]["val_loss"],
        train_acc=tv.value_accuracy(m, X[tr], y[tr]),
        val_acc=tv.value_accuracy(m, X[va], y[va]),
        split_optimal=tv.optimal_move_rate(tv.NetPlayer(m), best),
    )
    m, h, sec = tv.train(X, y, epochs=300, seed=0)
    player = tv.NetPlayer(m)
    out.update(
        final_seconds=sec,
        final_mse=h[-1]["loss"],
        final_acc=tv.value_accuracy(m, X, y),
        params=m.n_params(),
        optimal=tv.optimal_move_rate(player, best),
        random_optimal=tv.random_optimal_rate(best),
    )
    out["matches"] = tv.evaluate(player, best, n_games=1000, seed=0)
    out["matches_random"] = tv.evaluate(tv.random_player(100), best, n_games=1000, seed=0)
    out["vs_minimax_all"] = {k: dict(v) for k, v in tv.vs_minimax_all_starts(player, best).items()}
    return out


def ws_stats() -> dict:
    sol = wss.solve()
    idx = np.arange(ws.N_STATES)
    turn, wolf = idx % 2, (idx // 2) // ws.N_COMB
    P, R, T = sol.possible, sol.reachable_mask, sol.terminal_mask
    win = np.where(sol.value == 1, turn, 1 - turn)
    out = {
        "solve_seconds": sol.seconds,
        "n_index": int(ws.N_STATES),
        "legal": int(P.sum()),
        "reachable": int(R.sum()),
        "legal_terminal": int((P & T).sum()),
        "reachable_terminal": int((R & T).sum()),
        "reachable_nonterminal": int((R & ~T).sum()),
        "wolf_share_reachable": float((win[R & ~T] == ws.WOLF).mean()),
        "wolf_share_legal": float((win[P & ~T] == ws.WOLF).mean()),
        "end_wolf_home": int((R & T & (wolf < 4)).sum()),
        "end_wolf_blocked": int((R & T & (turn == ws.WOLF) & (wolf >= 4)).sum()),
        "end_sheep_stuck": int((R & T & (turn == ws.SHEEP) & (wolf >= 4)).sum()),
        "max_depth": int(sol.depth[R].max()),
        "starts": [],
    }
    for (col, first), _ in wss.START_BITS.items():
        s = ws.initial_state(col, first)
        v = sol.value_of(s)
        winner = s.turn if v == 1 else 1 - s.turn
        out["starts"].append({"col": col, "first": first, "winner": ws.SIDE_NAMES[winner], "depth": sol.depth_of(s)})
    return out


def error_concentration(games: int = 1000) -> dict:
    """Gdzie sieć-owce (d = 1) oddaje wygraną w partiach z idealnym losowym wilkiem.

    Partia kończy się na pierwszym błędzie owiec; liczymy, w ilu różnych pozycjach
    padają pierwsze błędy i ile partii przypada na najczęstszą z nich.
    """
    from collections import Counter

    from wilk import ws_value as wv

    sol = wss.load_solution()
    out = {}
    for name in ("B_none", "B_path"):
        path = DATA_DIR / f"ws_value_{name}.npz"
        if not path.exists():
            continue
        net, wolf, starts = wv.NetPlayer(Sequential.from_file(path)), wv.IdealPlayer(sol, rng=1), wv.all_starts()
        first: Counter = Counter()
        for g in range(games):
            s = starts[g % 8]
            while not ws.is_terminal(s):
                if s.turn == ws.SHEEP:
                    m = net(s)
                    if sol.value_of(s) == 1 and sol.value_of(ws.apply(s, m)) == 1:
                        first[ws.state_index(s)] += 1
                        break
                else:
                    m = wolf(s)
                s = ws.apply(s, m)
        top, top_n = first.most_common(1)[0] if first else (None, 0)
        out[name] = {
            "games": games,
            "lost": int(sum(first.values())),
            "positions": len(first),
            "top_games": int(top_n),
            "top_depth": sol.depth_of(ws.index_to_state(top)) if top is not None else None,
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    out = {"nn": nn_stats(), "ttt": ttt_stats(), "ws": ws_stats(), "errors": error_concentration()}
    (DATA_DIR / "basics.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=int))
    print(f"zapisano basics.json ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
