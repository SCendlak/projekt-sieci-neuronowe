"""Eksperymenty z siecią wartości uczoną nadzorowanie (zadanie 5).

Uruchomienie (z katalogu projektu)::

    uv run python scripts/train_supervised.py                 # wszystko
    uv run python scripts/train_supervised.py --stages matches
    uv run python scripts/train_supervised.py --quick         # mały budżet (nadpisuje wyniki w data/!)

Etapy (``--stages``, domyślnie wszystkie po kolei):

* ``variants`` – cele A i B × wagi: brak, wyrównujące klasy, pozycje
  decyzyjne owiec ×10 (``ws_value.decision_mask``); wagi
  modeli w ``data/ws_value_<cel>_<wagi>.npz``; wybór modelu finalnego
  (``data/ws_value.npz``) na podstawie zbioru walidacyjnego;
* ``matches`` – partie: sieć jako owce przeciw idealnemu wilkowi, sieć jako
  wilk przeciw owcom z pomyłkami, gracz losowy i idealny jako odniesienie;
* ``general`` – uogólnianie: trening na 0,1% … 80% stanów;
* ``size`` – rozmiar pierwszej warstwy ukrytej: 32, 64, 128;
* ``errors`` – przykładowe błędne ruchy sieci-owiec na zbiorze testowym.

Wyniki trafiają do ``data/ws_supervised.json`` (każdy etap nadpisuje tylko
swoje klucze), a notebook 04 tylko je wczytuje i rysuje.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time

from wilk import wolfsheep as ws
from wilk import ws_value as wv
from wilk.nn import MSE, Adam, Sequential, fit_steps
from wilk.wolfsheep_solve import DATA_DIR, load_solution

RESULTS = DATA_DIR / "ws_supervised.json"
FINAL = wv.MODEL_PATH
DECISION = None  # maska pozycji decyzyjnych owiec, liczona w main()
STAGES = ("variants", "matches", "general", "size", "errors")


def load_results() -> dict:
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def save_results(res: dict) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=1, ensure_ascii=False))


def model_path(kind: str, wmode: str) -> str:
    return str(DATA_DIR / f"ws_value_{kind}_{wmode}.npz")


def train_one(sol, split, kind, wmode, train_idx, cfg, hidden=(128, 64), seed=0):
    """Trenuje jeden model; zwraca (model, info)."""
    X = wv.encode_indices(train_idx)
    y = wv.targets(sol, train_idx, kind)
    w = wv.sample_weights(sol, train_idx, wmode, cfg["path_factor"])
    vsub = split["val"][: cfg["val_subset"]]
    Xv, yv = wv.encode_indices(vsub), wv.targets(sol, vsub, kind)
    wvv = wv.sample_weights(sol, vsub, wmode, cfg["path_factor"])
    model = wv.build_model(hidden, seed=seed)
    t0 = time.perf_counter()
    hist = fit_steps(
        model,
        X,
        y,
        MSE(),
        Adam(lr=cfg["lr"]),
        steps=cfg["steps"],
        batch_size=cfg["batch"],
        X_val=Xv,
        y_val=yv,
        eval_every=cfg["eval_every"],
        patience=cfg["patience"],
        seed=seed + 1,
        sample_weight=w,
        val_sample_weight=wvv,
    )
    secs = time.perf_counter() - t0
    info = {
        "kind": kind,
        "weights": wmode,
        "hidden": list(hidden),
        "n_train": int(len(train_idx)),
        "n_params": model.n_params(),
        "seconds": secs,
        "steps_done": hist[-1]["step"],
        "best_step": hist[-1].get("best_step"),
        "epochs_done": hist[-1]["epoch"],
        "history": hist,
    }
    return model, info


def stage_variants(sol, split, cfg, res):
    out = {}
    for kind in ("A", "B"):
        for wmode in ("none", "bal", "path"):
            name = f"{kind}_{wmode}"
            model, info = train_one(sol, split, kind, wmode, split["train"], cfg)
            model.save(model_path(kind, wmode))
            info["val"] = wv.position_metrics(model, sol, split["val"], DECISION)
            info["test"] = wv.position_metrics(model, sol, split["test"], DECISION)
            out[name] = info
            print(
                f"[variants] {name}: {info['seconds']:.0f} s, kroki {info['steps_done']}, "
                f"test keep_win owce {info['test']['keep_win_sheep']:.4f} wilk {info['test']['keep_win_wolf']:.4f}",
                flush=True,
            )
    # wybór modelu finalnego na walidacji: najpierw owce (główna trudność), potem wilk
    best = max(out, key=lambda n: (out[n]["val"]["keep_win_sheep"], out[n]["val"]["keep_win_wolf"]))
    shutil.copy(model_path(*best.split("_")), FINAL)
    res["variants"] = out
    res["final"] = {"name": best, "rule": "max keep_win_sheep na walidacji, przy remisie keep_win_wolf"}
    res["random_test"] = wv.random_position_metrics(sol, split["test"], DECISION)
    res["decision"] = {
        "states": int(DECISION.sum()),
        "in_train": int(DECISION[split["train"]].sum()),
        "factor": cfg["path_factor"],
    }
    res["split"] = {k: int(len(v)) for k, v in split.items()}
    res["config"] = cfg
    print(f"[variants] model finalny: {best}", flush=True)


def stage_matches(sol, cfg, res):
    n = cfg["games"]
    final = res["final"]["name"]
    rows = []

    def add(wolf_name, sheep_name, wolf, sheep, games, note=""):
        t0 = time.perf_counter()
        r = wv.match(wolf, sheep, games)
        r.update({"wolf": wolf_name, "sheep": sheep_name, "note": note, "seconds": time.perf_counter() - t0})
        rows.append(r)
        print(
            f"[matches] wilk={wolf_name:<22} owce={sheep_name:<22} owce wygrywają {r['sheep_wins']}/{games}", flush=True
        )

    nets = {name: wv.NetPlayer(Sequential.from_file(model_path(*name.split("_")))) for name in res["variants"]}
    # 1. sieć jako owce przeciw idealnemu wilkowi
    for name, net in nets.items():
        add("idealny deterministyczny", f"sieć {name}", wv.IdealPlayer(sol), net, 8, "1 partia na start")
        add("idealny losowy", f"sieć {name}", wv.IdealPlayer(sol, rng=1), net, n)
    add("idealny losowy", "idealne", wv.IdealPlayer(sol, rng=2), wv.IdealPlayer(sol, rng=3), n)
    add("idealny losowy", "losowe", wv.IdealPlayer(sol, rng=4), wv.RandomPlayer(5), n)
    # 2. wilki przeciw owcom z pomyłkami
    net = nets[final]
    sheep_variants = [(f"idealne, ε={e}", e) for e in (0.0, 0.05, 0.1, 0.3)] + [("losowe", None)]
    for wolf_name, make_wolf in [
        (f"sieć {final}", lambda: net),
        ("idealny losowy", lambda: wv.IdealPlayer(sol, rng=6)),
        ("losowy", lambda: wv.RandomPlayer(7)),
    ]:
        for j, (sheep_name, eps) in enumerate(sheep_variants):
            sheep = (
                wv.RandomPlayer(100 + j)
                if eps is None
                else wv.NoisyPlayer(wv.IdealPlayer(sol, rng=200 + j), eps, rng=300 + j)
            )
            add(wolf_name, sheep_name, make_wolf(), sheep, n)
    res["matches"] = rows


def stage_general(sol, split, cfg, res):
    final = res["final"]["name"]
    kind, wmode = final.split("_")
    n_all = sum(len(v) for v in split.values())
    out = []
    for frac in cfg["fractions"]:
        n_tr = int(round(frac * n_all))
        if n_tr >= len(split["train"]):
            info = dict(res["variants"][final])
            model = Sequential.from_file(model_path(kind, wmode))
            info["n_train"] = len(split["train"])
        else:
            model, info = train_one(sol, split, kind, wmode, split["train"][:n_tr], cfg)
            info["test"] = wv.position_metrics(model, sol, split["test"], DECISION)
        info = {k: v for k, v in info.items() if k not in ("history", "val")}
        info["fraction"] = frac
        r = wv.match(wv.IdealPlayer(sol, rng=11), wv.NetPlayer(model), cfg["games"])
        info["sheep_vs_ideal_wolf"] = r
        det = wv.match(wv.IdealPlayer(sol), wv.NetPlayer(model), 8)
        info["sheep_vs_ideal_wolf_det"] = det
        out.append(info)
        print(
            f"[general] {frac:.3%}: n={info['n_train']}, kroki {info['steps_done']}, "
            f"keep_win owce {info['test']['keep_win_sheep']:.4f}, wilk {info['test']['keep_win_wolf']:.4f}, "
            f"wygrane owiec z idealnym wilkiem {r['sheep_wins']}/{r['games']}",
            flush=True,
        )
    res["general"] = out


def stage_size(sol, split, cfg, res):
    final = res["final"]["name"]
    kind, wmode = final.split("_")
    out = []
    for hidden in cfg["sizes"]:
        if tuple(hidden) == (128, 64):
            info = {k: v for k, v in res["variants"][final].items() if k not in ("history", "val")}
            model = Sequential.from_file(model_path(kind, wmode))
        else:
            model, info = train_one(sol, split, kind, wmode, split["train"], cfg, hidden=tuple(hidden))
            info = {k: v for k, v in info.items() if k != "history"}
            info["test"] = wv.position_metrics(model, sol, split["test"], DECISION)
        info["sheep_vs_ideal_wolf"] = wv.match(wv.IdealPlayer(sol, rng=12), wv.NetPlayer(model), cfg["games"])
        out.append(info)
        print(
            f"[size] {hidden}: {info['n_params']} parametrów, keep_win owce {info['test']['keep_win_sheep']:.4f}, "
            f"wygrane owiec {info['sheep_vs_ideal_wolf']['sheep_wins']}/{cfg['games']}",
            flush=True,
        )
    res["size"] = out


def stage_errors(sol, split, res, n_examples=3):
    model = Sequential.from_file(FINAL)
    test = split["test"]
    _, _, turn = wv.decode(test)
    cand = test[(turn == ws.SHEEP) & (sol.value[test] == 1)]
    chosen = wv.chosen_children(model, cand)
    bad = cand[sol.value[chosen] != -1]
    net = wv.NetPlayer(model)
    examples = []
    # najpierw pozycje najbliżej końca (najłatwiejsze do pokazania)
    for i in sorted(bad.tolist(), key=lambda i: int(sol.depth[i]))[:n_examples]:
        s = ws.index_to_state(i)
        scores = net.move_scores(s)
        examples.append(
            {
                "index": int(i),
                "depth": int(sol.depth[i]),
                "net_move": list(net(s)),
                "best_moves": [list(m) for m in sorted(sol.best_moves(s))],
                "moves": [
                    {"move": list(m), "net": scores[m], "value": val, "plies": d} for m, val, d in sol.move_table(s)
                ],
            }
        )
    res["errors"] = {"n_bad": int(len(bad)), "n_candidates": int(len(cand)), "examples": examples}
    print(f"[errors] błędne ruchy sieci-owiec na teście: {len(bad)}/{len(cand)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument(
        "--quick",
        action="store_true",
        help="mały budżet, do sprawdzenia, czy wszystko się spina; nadpisuje wyniki w data/",
    )
    args = ap.parse_args()

    cfg = {
        "steps": args.steps,
        "batch": 256,
        "lr": 1e-3,
        "eval_every": 5000,
        "patience": 8,
        "path_factor": 10.0,
        "val_subset": 20000,
        "games": args.games,
        "fractions": [0.001, 0.01, 0.05, 0.2, 0.8],
        "sizes": [[32, 16], [64, 32], [128, 64]],
    }
    if args.quick:
        cfg.update(steps=600, eval_every=200, games=16, val_subset=2000)

    global DECISION
    sol = load_solution()
    split = wv.load_split(sol)
    DECISION = wv.decision_mask(sol)
    res = load_results()
    t0 = time.perf_counter()
    for stage in args.stages.split(","):
        ts = time.perf_counter()
        if stage == "variants":
            stage_variants(sol, split, cfg, res)
        elif stage == "matches":
            stage_matches(sol, cfg, res)
        elif stage == "general":
            stage_general(sol, split, cfg, res)
        elif stage == "size":
            stage_size(sol, split, cfg, res)
        elif stage == "errors":
            stage_errors(sol, split, res)
        else:
            raise SystemExit(f"nieznany etap {stage}")
        res.setdefault("stage_seconds", {})[stage] = time.perf_counter() - ts
        save_results(res)
        print(f"== etap {stage}: {time.perf_counter() - ts:.0f} s", flush=True)
    print(f"razem {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
