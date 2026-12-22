"""Eksport modeli, rozwiązania i wektorów testowych dla aplikacji prezentacyjnej (presentation/).

Zapisuje do ``presentation/data/``:

* ``model_rl.json``, ``model_sup.json``: wagi sieci (float64, base64, little endian,
  macierze W wierszami: ``W[i, j]`` pod ``i * out + j``) i opis graczy z ``data/final_player.json``;
* ``solver.bin``: jeden bajt ze znakiem na indeks stanu: ``v * (d + 1)``, 0 dla pozycji
  niemożliwej (``v`` wynik z perspektywy strony na ruchu, ``d`` półruchy do końca);
* ``testvectors.json``: ok. 2000 pozycji z legalnymi ruchami (w kolejności generowania),
  końcem gry, wyjściami obu sieci, ruchem wybranym przez każdego gracza, kodem z solvera,
  typem pozycji (``ws_graph.position_types``) i ruchem idealnym.
  Strona w trybie ``?selftest`` i ``presentation/selftest.mjs`` sprawdzają z nimi zgodność JS.

    uv run python scripts/export_web.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from wilk import wolfsheep as ws
from wilk import ws_graph
from wilk import ws_search as wsr
from wilk import ws_value as wv
from wilk.nn import Dense, Sequential, predict_batched
from wilk.wolfsheep_solve import DATA_DIR, load_solution

OUT = Path(__file__).resolve().parents[1] / "presentation" / "data"


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f8").tobytes()).decode()


def export_model(model: Sequential, info: dict) -> dict:
    layers = []
    for layer in model.layers:
        if isinstance(layer, Dense):
            layers.append(
                {
                    "type": "dense",
                    "in": layer.in_features,
                    "out": layer.out_features,
                    "W": b64(layer.params["W"]),
                    "b": b64(layer.params["b"]),
                }
            )
        else:
            layers.append({"type": type(layer).__name__.lower()})
    return {**info, "n_params": model.n_params(), "layers": layers}


def moves_of(idx: np.ndarray) -> list[list[list[int]]]:
    _, valid, src, dst = wv.children(idx)
    return [[[int(src[r, j]), int(dst[r, j])] for j in np.flatnonzero(valid[r])] for r in range(len(idx))]


def facts(players: dict, n_vectors: int) -> dict:
    """Liczby do przewodnika w aplikacji (z plików wyników w data/)."""

    def load(name: str) -> dict | list | None:
        p = DATA_DIR / name
        return json.loads(p.read_text()) if p.exists() else None

    basics, sup, search, final, seeds = (
        load(n) for n in ("basics.json", "ws_supervised.json", "ws_search.json", "ws_final.json", "ws_td_seeds.json")
    )
    rl_name, sup_name = players["najlepszy RL"]["name"], players["najlepszy nadzorowany"]["name"]
    rl_tag = players["najlepszy RL"]["file"].removeprefix("td_").removesuffix("_model.npz")
    curve = load(f"ws_td_{rl_tag}.json")
    out: dict = {"test_vectors": n_vectors}
    if curve:
        last = curve["curve"][-1]
        out["rl"] = {
            "name": rl_name,
            "lam": curve["cfg"]["lam"],
            "games": last["games"],
            "seconds": last["train_seconds"],
            "states": last["states_seen"],
            "gamma": curve["cfg"]["gamma"],
        }
    if final:
        for role, key in (("najlepszy RL", "rl"), ("najlepszy nadzorowany", "sup")):
            row = next((r for r in final["table_b"] if r["role"] == role), None)
            if row:
                out.setdefault(key, {}).update(losses=row["losses"], loss_games=row["games"], det=row["sheep_vs_det"])
    if seeds:
        lam = "0.7" if "0.7" in rl_tag else "0"
        out.setdefault("rl", {})["seeds"] = {k: seeds["summary"][lam][k] for k in ("losses_d1", "losses_d3")}
    if sup and search:
        v = search["tune"]["variants"].get(sup_name, {})
        out["sup"] = {
            **out.get("sup", {}),
            "name": sup_name,
            "n_train": sup["split"]["train"],
            "factor": v.get("factor", sup["config"].get("path_factor")),
            "seconds": v.get("seconds"),
            "decision_states": sup["decision"]["states"],
            "depth": players["najlepszy nadzorowany"]["depth"],
        }
    if basics:
        ws_ = basics["ws"]
        out["solver"] = {
            "legal": ws_["legal"],
            "reachable": ws_["reachable"],
            "seconds": ws_["solve_seconds"],
            "max_depth": ws_["max_depth"],
        }
        out["nn"] = {"gc_max": max(basics["nn"]["gc_bce"], basics["nn"]["gc_mse"])}
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sol = load_solution()
    players = json.loads((DATA_DIR / "final_player.json").read_text())
    rl_info, sup_info = players["najlepszy RL"], players["najlepszy nadzorowany"]
    rl = Sequential.from_file(DATA_DIR / rl_info["file"])
    sup = Sequential.from_file(DATA_DIR / sup_info["file"])
    for name, model, info in (("model_rl.json", rl, rl_info), ("model_sup.json", sup, sup_info)):
        (OUT / name).write_text(json.dumps(export_model(model, info)))

    code = np.where(sol.value == 0, 0, sol.value.astype(np.int16) * (sol.depth.astype(np.int16) + 1)).astype(np.int8)
    (OUT / "solver.bin").write_bytes(code.tobytes())

    # pozycje testowe
    rng = np.random.default_rng(2025)
    reach_nt = np.flatnonzero(sol.reachable_mask & ~sol.terminal_mask)
    reach_t = np.flatnonzero(sol.reachable_mask & sol.terminal_mask)
    possible = np.flatnonzero(sol.possible)
    picked = [
        rng.choice(reach_nt, 1200, replace=False),
        rng.choice(reach_t, 300, replace=False),
        rng.choice(possible, 200, replace=False),
    ]
    # pozycje z partii: sieć RL (owce i wilk) przeciw idealnemu losowemu przeciwnikowi
    game_states = []
    for g in range(12):
        start = wv.all_starts()[g % 8]
        net = wv.NetPlayer(rl)
        ideal = wv.IdealPlayer(sol, rng=g)
        _, game = wv.play(ideal, net, start) if g % 2 == 0 else wv.play(net, ideal, start)
        game_states += [ws.state_index(s) for s in game]
    picked.append(np.array(game_states[:300], dtype=np.int64))
    idx = np.unique(np.concatenate(picked))

    term, tval = wv.rule_terminal(idx)
    rl_v = predict_batched(rl, wv.encode_indices(idx))[:, 0]
    sup_v = predict_batched(sup, wv.encode_indices(idx))[:, 0]
    moves = moves_of(idx)
    rl_player, sup_player = wsr.SearchPlayer(rl, rl_info["depth"]), wsr.SearchPlayer(sup, sup_info["depth"])
    types = ws_graph.position_types(sol, idx)
    vectors = []
    for k, i in enumerate(idx):
        s = ws.index_to_state(i)
        w = ws.winner(s)
        vectors.append(
            {
                "index": int(i),
                "sheep": int(s.sheep),
                "wolf": int(s.wolf),
                "turn": int(s.turn),
                "moves": moves[k],
                "terminal": bool(term[k]),
                "winner": -1 if w is None else int(w),
                "rl_v": float(rl_v[k]),
                "sup_v": float(sup_v[k]),
                "rl_move": None if term[k] else list(rl_player(s)),
                "sup_move": None if term[k] else list(sup_player(s)),
                "solver": int(code[i]),
                "type": int(types[k]),
                "ideal_move": None if term[k] else list(min(sol.best_moves(s, fastest=True))),
            }
        )
    (OUT / "testvectors.json").write_text(
        json.dumps({"rl_depth": rl_info["depth"], "sup_depth": sup_info["depth"], "vectors": vectors})
    )
    (OUT / "facts.json").write_text(json.dumps(facts(players, len(vectors)), ensure_ascii=False, indent=1))
    sizes = {p.name: p.stat().st_size for p in sorted(OUT.iterdir())}
    print(f"wektory testowe: {len(vectors)}, pliki: {sizes}")


if __name__ == "__main__":
    main()
