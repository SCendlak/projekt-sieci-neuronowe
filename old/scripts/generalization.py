"""Test uogólniania: czy sieć gubi się na pozycjach spoza rozkładu treningowego (zadanie 13).

1. Utrzymanie wygranej w grupach A (widziane w treningu), B (osiągalne, niewidziane)
   i C (nieosiągalne ze startów) dla sieci RL i nadzorowanej, przy d = 1 i d = 3,
   osobno dla wilka i owiec oraz dla pozycji krytycznych (``ws_novelty``).
2. Partie owce = sieć, wilk = idealny losowy: z losowych pozycji grupy C wygranych
   dla owiec oraz z niestandardowych startów (owce na wierszu 1, wilk na dowolnym
   ciemnym polu wierszy 5 do 8).
3. Przykłady na pokaz: pozycje nieosiągalne ze startów, w których sieć RL traci
   wygraną, i takie, w których mimo nowości wygrywa.

Wyniki: ``data/ws_generalization.json`` (pełne), ``presentation/data/generalization.json``
(tabelka i przykłady dla edytora pozycji) oraz ``presentation/data/novelty.bin``
(bajt na indeks stanu, bity z ``ws_novelty``).

    uv run python scripts/generalization.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from wilk import wolfsheep as ws
from wilk import ws_novelty as nv
from wilk import ws_search as wsr
from wilk import ws_value as wv
from wilk.nn import Sequential
from wilk.wolfsheep_solve import DATA_DIR, load_solution

OUT_WEB = nv.PRESENTATION_DATA


def state_dict(s: ws.State) -> dict:
    return {"sheep": int(s.sheep), "wolf": int(s.wolf), "turn": int(s.turn)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="małe próbki (test dymny)")
    ap.add_argument("--seed", type=int, default=13013)
    args = ap.parse_args()
    n_pos = 2000 if args.quick else 20000
    n_games = 100 if args.quick else 1000
    n_custom = 20 if args.quick else 200
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()

    sol = load_solution()
    seen_rl = nv.rl_seen_from_export()
    seen_sup = nv.sup_train_mask(sol)
    flags = nv.novelty_flags(sol, seen_rl, seen_sup)
    flags.tofile(OUT_WEB / "novelty.bin")

    players = json.loads((DATA_DIR / "final_player.json").read_text(encoding="utf-8"))
    nets = {
        "rl": (players["najlepszy RL"], seen_rl),
        "sup": (players["najlepszy nadzorowany"], seen_sup),
    }
    models = {k: Sequential.from_file(DATA_DIR / info["file"]) for k, (info, _) in nets.items()}

    legal = nv.legal_mask(sol)
    counts = {
        "legal": int(legal.sum()),
        "reachable": int(sol.reachable_mask.sum()),
        "unreachable_legal": int((legal & ~sol.reachable_mask).sum()),
        "unreachable_won_nonterminal": int((legal & ~sol.reachable_mask & ~sol.terminal_mask).sum()),
        "seen_rl": int(seen_rl.sum()),
        "seen_sup": int(seen_sup.sum()),
    }

    # 1. utrzymanie wygranej w grupach
    table = []
    for key, (info, seen) in nets.items():
        grp = nv.groups(sol, seen)
        for gname, idx in grp.items():
            part = nv.sample(idx, n_pos, rng)
            for depth in (1, 3):
                t = time.perf_counter()
                m = nv.keep_win(sol, models[key], part, depth)
                table.append(
                    {"net": key, "name": info["name"], "group": gname, "depth": depth, "group_size": int(len(idx)), **m}
                )
                print(
                    f"{key} {gname} d={depth}: owce {m['keep_sheep']:.4f} (n={m['n_sheep']}), "
                    f"wilk {m['keep_wolf']:.4f} (n={m['n_wolf']}), krytyczne owiec {m['keep_sheep_critical']}, "
                    f"{time.perf_counter() - t:.1f} s"
                )

    # 2. partie
    won = nv.won_positions(sol)
    sheep_win_c = won[~sol.reachable_mask[won] & ((won % 2) == ws.SHEEP)]
    starts_idx = nv.sample(sheep_win_c, n_games, rng)
    rng.shuffle(starts_idx)
    starts_c = [ws.index_to_state(int(i)) for i in starts_idx]
    sheep_win_std = won[sol.reachable_mask[won] & ((won % 2) == ws.SHEEP)]
    starts_b_idx = nv.sample(sheep_win_std[~seen_rl[sheep_win_std]], n_games, rng)
    starts_b = [ws.index_to_state(int(i)) for i in starts_b_idx]
    game_players = {
        "rl_d1": wv.NetPlayer(models["rl"]),
        "rl_d3": wsr.SearchPlayer(models["rl"], 3),
        "sup_d3": wsr.SearchPlayer(models["sup"], 3),
    }
    games = {}
    for pname, player in game_players.items():
        for gname, starts in (("C", starts_c), ("B_rl", starts_b)):
            t = time.perf_counter()
            r = nv.sheep_losses(player, sol, starts, seed=args.seed + 1)
            games[f"{pname}_{gname}"] = {k: v for k, v in r.items() if k != "lost_starts"}
            dt = time.perf_counter() - t
            print(f"partie {pname} z grupy {gname}: {r['losses']}/{r['games']} przegranych ({dt:.0f} s)")

    custom = []
    for c in nv.custom_starts(sol):
        row = {k: v for k, v in c.items() if k != "state"}
        if c["winner"] == "owce":
            for pname in ("rl_d1", "sup_d3"):
                r = nv.sheep_losses(game_players[pname], sol, [c["state"]] * n_custom, seed=args.seed + 2)
                row[pname] = {"games": r["games"], "losses": r["losses"], "ci": r["ci"]}
        custom.append(row)
    print(f"starty niestandardowe: {len(custom)}, wygrane owiec: {sum(c['winner'] == 'owce' for c in custom)}")

    # 3. przykłady na pokaz: niestandardowe starty (owce na wierszu 1, wilk w innym miejscu),
    # najpierw te, w których sieć RL najczęściej przegrywa, potem nowe starty, w których nie przegrywa
    def example(c: dict, kind: str) -> dict:
        r = c["rl_d1"]
        who = "zaczyna wilk" if c["turn"] == "wilk" else "zaczynają owce"
        if kind == "gubi":
            label = f"Wilk na {c['square']}, {who}: sieć RL przegrywa {r['losses']}/{r['games']}"
        else:
            label = f"Wilk na {c['square']}, {who}: sieć RL wygrywa {r['games'] - r['losses']}/{r['games']}"
        return {
            "kind": kind,
            "index": c["index"],
            **state_dict(ws.index_to_state(c["index"])),
            "depth": c["depth"],
            "square": c["square"],
            "first": c["turn"],
            "rl_losses": r["losses"],
            "rl_games": r["games"],
            "sup_losses": c["sup_d3"]["losses"],
            "label": label,
        }

    novel = [c for c in custom if not c["reachable"] and "rl_d1" in c]
    worst = sorted(novel, key=lambda c: -c["rl_d1"]["losses"])
    examples = [example(c, "gubi") for c in worst[:4] if c["rl_d1"]["losses"] > 0]
    best = [c for c in sorted(novel, key=lambda c: (c["rl_d1"]["losses"], c["square"])) if c["rl_d1"]["losses"] == 0]
    examples += [example(c, "radzi") for c in best[:3]]

    result = {
        "seed": args.seed,
        "quick": args.quick,
        "counts": counts,
        "keep_win": table,
        "games": games,
        "custom_starts": custom,
        "examples": examples,
        "seconds": time.perf_counter() - t0,
    }
    (DATA_DIR / "ws_generalization.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    web = {
        "keep_win": [
            {k: r[k] for k in ("net", "group", "depth", "keep_sheep", "keep_wolf", "n_sheep", "n_wolf")} for r in table
        ],
        "games": games,
        "examples": examples,
    }
    (OUT_WEB / "generalization.json").write_text(json.dumps(web, ensure_ascii=False), encoding="utf-8")
    print(f"gotowe w {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
