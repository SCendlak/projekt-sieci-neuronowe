"""Eksport danych widoku „Drzewo ruchów” w aplikacji.

Zapisuje ``presentation/data/tree.bin`` (po jednym wpisie na indeks stanu, 2 301 440 indeksów):

* ``uint16`` kod log10 liczby wszystkich partii z pozycji (``ws_tree.encode_log``),
* ``uint16`` kod log10 liczby partii wygranych przez owce,
* ``uint8`` numer ruchu wybranego przez sieć RL (kolejność legalnych ruchów, 255 poza grą),

trzy bloki po kolei, little endian. Liczby partii w drzewie przyciętym filtrem
(strategia sieci, strategia idealna) aplikacja liczy sama dla poddrzewa fokusu;
dla startu domyślnego wartości kontrolne są w ``presentation/data/tree_meta.json``
i ``data/ws_tree.json``.

    uv run python scripts/export_tree.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from wilk import wolfsheep as ws
from wilk import ws_tree as wt
from wilk import ws_value as wv
from wilk.nn import Sequential
from wilk.wolfsheep_solve import DATA_DIR, load_solution

OUT = Path(__file__).resolve().parents[1] / "presentation" / "data"


def sci(x: float) -> str:
    return f"{x:.3e}"


def main() -> None:
    t0 = time.perf_counter()
    sol = load_solution()
    players = json.loads((DATA_DIR / "final_player.json").read_text(encoding="utf-8"))
    info = players["najlepszy RL"]
    model = Sequential.from_file(DATA_DIR / info["file"])
    rl = wt.rl_move_index(sol, model)
    total, sheep = wt.game_counts(sol)
    with (OUT / "tree.bin").open("wb") as f:
        f.write(wt.encode_log(total).astype("<u2").tobytes())
        f.write(wt.encode_log(sheep).astype("<u2").tobytes())
        f.write(rl.tobytes())

    starts = []
    for s in wv.all_starts():
        i = ws.state_index(s)
        starts.append(
            {
                "index": int(i),
                "wolf": int(s.wolf),
                "first": "wilk" if s.turn == ws.WOLF else "owce",
                "games": float(total[i]),
                "sheep_wins": float(sheep[i]),
            }
        )
    default = ws.state_index(ws.initial_state())
    filters = {"all": {"games": float(total[default]), "sheep_wins": float(sheep[default])}}
    for side, sname in ((ws.SHEEP, "owce"), (ws.WOLF, "wilk")):
        for mode in ("net", "ideal"):
            t, s_ = wt.game_counts(sol, side, mode, rl)
            filters[f"{mode}_{sname}"] = {"games": float(t[default]), "sheep_wins": float(s_[default])}
    meta = {
        "n_states": int(ws.N_STATES),
        "rl_player": info["name"],
        "starts": starts,
        "all_starts_games": float(sum(x["games"] for x in starts)),
        "default_start": int(default),
        "filters_default": filters,
        "encoding": "uint16 log10 kod: 0 = zero, inaczej round(1000*log10(x)) + 1; bloki: wszystkie, owce, wybór RL",
    }
    (OUT / "tree_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (DATA_DIR / "ws_tree.json").write_text(
        json.dumps({**meta, "size_bytes": (OUT / "tree.bin").stat().st_size}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(
        "partie z startów:",
        ", ".join(f"{x['wolf']}/{x['first']}: {sci(x['games'])}" for x in starts),
        "| razem",
        sci(meta["all_starts_games"]),
    )
    for k, v in filters.items():
        print(f"  start domyślny, {k}: {sci(v['games'])} partii, owce wygrywają {v['sheep_wins'] / v['games']:.6f}")
    print(f"tree.bin {(OUT / 'tree.bin').stat().st_size} B ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
