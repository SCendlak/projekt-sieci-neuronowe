"""Eksport modeli z PyTorcha do aplikacji webowej (Now/presentation/data).

Aplikacja webowa i skrypty eksportu danych (graf gry, drzewo partii, uogólnianie) pochodzą
z wersji NumPy w ``old/``. Kodowanie wejścia (65 liczb), architektura sieci (65, 128, 64, 1)
i format podziału danych są w obu wersjach te same, więc wystarczy przepisać wagi.

Dwa kroki, każdy w swoim środowisku:

    cd Now && uv run python scripts/web_export.py convert      # PyTorch -> .npz w Now/presentation/build
    cd old && uv run python ../Now/scripts/web_export.py export # stare skrypty eksportu na nowych wagach

albo oba naraz: ``cd Now && uv run python scripts/web_export.py all``.
Sieć nadzorowana z Now to zespół trzech sieci; animacja w przeglądarce pokazuje jedną sieć,
więc eksportujemy najlepszego członka zespołu (według walidacji).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

NOW = Path(__file__).resolve().parents[1]
OLD = NOW.parent / "old"
BUILD = NOW / "presentation" / "build"
WEB = NOW / "presentation" / "data"
DATA = NOW / "data"


def to_npz(state: dict, path: Path, prefix: str = "net.") -> None:
    """Warstwy ``Linear`` (W: out × in) do formatu ``wilk.nn.Sequential`` (W: in × out)."""
    arrays, config = {}, []
    lin = sorted({int(k[len(prefix) :].split(".")[0]) for k in state if k.startswith(prefix)})
    for n, i in enumerate(lin):
        w = state[f"{prefix}{i}.weight"].cpu().numpy().astype(np.float64)
        b = state[f"{prefix}{i}.bias"].cpu().numpy().astype(np.float64)
        arrays[f"{2 * n}.W"], arrays[f"{2 * n}.b"] = w.T.copy(), b
        last = n == len(lin) - 1
        config.append(
            {"type": "Dense", "in_features": w.shape[1], "out_features": w.shape[0], "init": "xavier" if last else "he"}
        )
        config.append({"type": "Tanh" if last else "ReLU"})
    arrays["__config__"] = np.array(json.dumps(config))
    np.savez(path, **arrays)


def convert() -> None:
    import torch

    BUILD.mkdir(parents=True, exist_ok=True)
    fp = json.loads((DATA / "final_player.json").read_text(encoding="utf-8"))
    res = json.loads((DATA / "06_rl.json").read_text(encoding="utf-8"))
    opt = json.loads((DATA / "03_optymalizacja.json").read_text(encoding="utf-8"))

    # sieć nadzorowana: najlepszy członek zespołu
    sup = torch.load(DATA / fp["supervised"]["file"], map_location="cpu", weights_only=True)
    if sup["class"] == "ValueEnsemble":
        best = int(np.argmax(opt["ensemble_val"]["keep_win_dec_czlonkowie"]))
        state = {k[len(f"members.{best}.") :]: v for k, v in sup["state"].items() if k.startswith(f"members.{best}.")}
        sup_name = f"nadzorowana (sieć {best + 1} z 3)"
    else:
        state, sup_name = sup["state"], "nadzorowana"
    to_npz(state, BUILD / "sup_model.npz")

    rl = torch.load(DATA / fp["rl"]["file"], map_location="cpu", weights_only=True)
    to_npz(rl["state"], BUILD / "rl_model.npz")
    run = res["chosen"]["run"]
    np.savez(BUILD / "rl.npz", visited=np.load(DATA / "td" / f"{run}_visited.npy"))  # już spakowane bity

    depth = {k: fp[k].get("depth", 1) for k in ("supervised", "rl")}
    lam = str(fp["rl"]["lam"]).rstrip("0").rstrip(".") if "." in str(fp["rl"]["lam"]) else str(fp["rl"]["lam"])
    rl_name = f"RL λ={lam}"
    players = {
        "zwycięzca": None,
        "najlepszy nadzorowany": {
            "name": sup_name,
            "kind": "nadzorowany",
            "file": "sup_model.npz",
            "depth": depth["supervised"],
        },
        "najlepszy RL": {"name": rl_name, "kind": "RL", "file": "rl_model.npz", "depth": depth["rl"]},
    }
    players["zwycięzca"] = players["najlepszy RL" if fp["winner"]["kind"] == "rl" else "najlepszy nadzorowany"]
    (BUILD / "final_player.json").write_text(json.dumps(players, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copy(DATA / "split.npz", BUILD / "ws_split.npz")

    # partie kontrolne graczy pokazywanych w przeglądarce (idealny wilk, ziarno jak w ocenie końcowej)
    sys.path.insert(0, str(NOW / "src"))
    from wio import game, nets, search
    from wio.solver import load_solution

    sol = load_solution()
    member = nets.ValueMLP()
    member.load_state_dict({f"net.{k[len('net.') :]}": v for k, v in state.items()})
    member.eval()
    n, seed = 1000, res["wolf_seed_final"]
    sup_losses = game.match(game.IdealPlayer(sol, rng=seed), search.SearchPlayer(member, depth["supervised"]), n)[
        "wolf_wins"
    ]
    rl_res = res["depth_final_1000"][f"rl_d{depth['rl']}"]
    extra = {
        "rl": {"losses": rl_res["losses"], "loss_games": rl_res["games"], "seconds": res["train_seconds"][run]},
        "sup": {"losses": sup_losses, "loss_games": n, "n_train": int(len(np.load(DATA / "split.npz")["train"]))},
    }
    (BUILD / "web_facts.json").write_text(json.dumps(extra, ensure_ascii=False, indent=1), encoding="utf-8")
    print("partie kontrolne:", extra, flush=True)
    print("convert:", sorted(p.name for p in BUILD.iterdir()), flush=True)


def export() -> None:
    """Uruchamiane w środowisku ``old`` (pakiet ``wilk``)."""
    os.environ["WILK_DATA"] = str(BUILD)
    sol_src = OLD / "data" / "wo_solution.npz"
    if not (BUILD / "wo_solution.npz").exists() and sol_src.exists():
        shutil.copy(sol_src, BUILD / "wo_solution.npz")
    sys.path.insert(0, str(OLD / "scripts"))
    WEB.mkdir(parents=True, exist_ok=True)

    import export_graph
    import export_tree
    import export_web
    import generalization
    from wilk import ws_novelty as nv

    export_web.OUT = export_graph.OUT = export_tree.OUT = generalization.OUT_WEB = WEB
    export_graph.FIG = BUILD / "figures"
    nv.PRESENTATION_DATA = WEB
    orig = nv.rl_seen_from_export
    nv.rl_seen_from_export = lambda data_dir=WEB: orig(data_dir)
    sys.argv = [sys.argv[0]]
    for mod in (export_web, export_graph, export_tree, generalization):
        print(f"== {mod.__name__}", flush=True)
        mod.main()


def facts() -> None:
    """Liczby do przewodnika w aplikacji, z wyników Now."""
    fp = json.loads((DATA / "final_player.json").read_text(encoding="utf-8"))
    res = json.loads((DATA / "06_rl.json").read_text(encoding="utf-8"))
    players = json.loads((BUILD / "final_player.json").read_text(encoding="utf-8"))
    web = json.loads((WEB / "facts.json").read_text(encoding="utf-8"))
    extra = json.loads((BUILD / "web_facts.json").read_text(encoding="utf-8"))
    run = res["chosen"]["run"]
    last = res["curves"][run][-1]
    out = {
        "test_vectors": web.get("test_vectors"),
        "rl": {
            "name": players["najlepszy RL"]["name"],
            "lam": fp["rl"]["lam"],
            "games": last["games"],
            "states": last.get("states_seen"),
            "gamma": 0.98,
            **extra["rl"],
        },
        "sup": {
            "name": players["najlepszy nadzorowany"]["name"],
            "factor": 30.0,
            "depth": players["najlepszy nadzorowany"]["depth"],
            **extra["sup"],
        },
        "solver": {"legal": 2013760, "reachable": 1788326, "max_depth": 44},
    }
    (WEB / "facts.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("facts:", out, flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "convert":
        convert()
    elif cmd == "export":
        export()
    elif cmd == "facts":
        facts()
    elif cmd == "all":
        convert()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        subprocess.run(["uv", "run", "python", str(Path(__file__).resolve()), "export"], cwd=OLD, check=True, env=env)
        facts()
    else:
        raise SystemExit(f"nieznane polecenie: {cmd}")


if __name__ == "__main__":
    main()
