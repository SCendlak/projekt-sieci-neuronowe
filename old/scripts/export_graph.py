"""Eksport grafu całej gry dla widoku „Graf gry” w aplikacji i rysunki do sprawozdania.

Zapisuje do ``presentation/data/``:

* ``graph_points.bin``: indeksy osiągalnych stanów (uint32, little endian) w kolejności
  rysowania (``ws_graph.ordered_points``); współrzędne liczy JS z ``graph_meta.json``;
* ``graph_flags.bin``: jeden bajt na punkt: 1 start, 2 stan końcowy, 4 pozycja
  decyzyjna (strona na ruchu wygrywa, ale co najmniej jeden ruch traci wygraną),
  8 błąd sieci RL (w pozycji wygranej dla strony na ruchu sieć bez przeszukiwania
  wybiera ruch tracący wygraną), 16 na idealnej partii z któregoś z 8 startów,
  32 pozycja odwiedzona przez sieć RL w treningu (mapa ``visited`` z checkpointu TD),
  64 pozycja ze zbioru treningowego sieci nadzorowanej, 128 pozycja krytyczna
  (dokładnie jeden ruch wygrywający);
* ``graph_meta.json``: liczności warstw, przegląd (poziom A: kubełki i przejścia),
  poziom C (strategia idealnych owiec razem ze strategią sieci RL za owce, sieć RL
  za wilka) z układem warstwowym, idealne partie, lejek policzalności i liczby.

Wynik i rysunki ``docs/figures/graf_*.png`` (z liczbami w ``data/ws_graph.json``).

    uv run python scripts/export_graph.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from wilk import wolfsheep as ws  # noqa: E402
from wilk import ws_graph as g  # noqa: E402
from wilk import ws_value as wv  # noqa: E402
from wilk.nn import Sequential  # noqa: E402
from wilk.wolfsheep_solve import DATA_DIR, load_solution  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation" / "data"
FIG = ROOT / "docs" / "figures"
SHEEP_C, WOLF_C, BG = "#338ced", "#e76624", "#0b0f17"


def rl_model() -> tuple[Sequential, dict]:
    players = json.loads((DATA_DIR / "final_player.json").read_text())
    info = players["najlepszy RL"]
    return Sequential.from_file(DATA_DIR / info["file"]), info


def rl_errors(sol, idx: np.ndarray, model: Sequential) -> np.ndarray:
    """Maska: w pozycji wygranej dla strony na ruchu sieć RL (d = 1) wybiera ruch tracący wygraną."""
    out = np.zeros(len(idx), dtype=bool)
    sel = np.flatnonzero((sol.depth[idx] > 0) & (sol.value[idx] == 1))
    for s in range(0, len(sel), 200_000):
        part = sel[s : s + 200_000]
        ch = wv.chosen_children(model, idx[part])
        out[part] = sol.value[ch] == 1
    return out


def rl_visited(info: dict) -> np.ndarray:
    """Mapa stanów odwiedzonych w treningu TD finalnego gracza RL (checkpoint obok pliku wag)."""
    ckpt = DATA_DIR / info["file"].replace("_model.npz", ".npz")
    with np.load(ckpt) as d:
        return np.unpackbits(d["visited"])[: ws.N_STATES].astype(bool)


def layout(sg: dict, starts) -> dict:
    """Węzły podgrafu z warstwą i pozycją pionową (barycentrum) dla poziomu C."""
    y = g.layered_y(sg["nodes"], sg["edges"])
    lay = g.layer_of(np.array(sg["nodes"], dtype=np.int64))
    where = {i: k for k, i in enumerate(sg["nodes"])}
    return {
        "nodes": [int(i) for i in sg["nodes"]],
        "layer": [int(v) for v in lay],
        "y": [round(float(v), 4) for v in y],
        "nflags": [int(f) for f in sg["nflags"]],
        "edges": [[int(a), int(b), int(f)] for a, b, f in sg["edges"]],
        "starts": [where[ws.state_index(s)] for s in starts if ws.state_index(s) in where],
        "stats": sg["stats"],
    }


def sankey_geometry(agg: dict) -> tuple[dict, list]:
    """Wysokości węzłów przeglądu ∝ √liczby, wstęgi dzielą wysokość proporcjonalnie do przepływu (jak w JS)."""
    counts = {(li, c): n for li, c, n in agg["nodes"]}
    maxn = max(counts.values())
    gap, scale = 0.012, 0.92
    nodes = {}
    for li in range(g.N_LAYERS):
        cls = [c for c in range(4) if (li, c) in counts]
        hs = [scale * np.sqrt(counts[(li, c)] / maxn) / 2.2 for c in cls]
        total = sum(hs) + gap * (len(hs) - 1)
        y = 0.5 - total / 2
        for c, h in zip(cls, hs, strict=True):
            nodes[(li, c)] = [y, h]
            y += h + gap
    out_tot, in_tot = {}, {}
    for li, a, b, n in agg["edges"]:
        out_tot[(li, a)] = out_tot.get((li, a), 0) + n
        in_tot[(li + 1, b)] = in_tot.get((li + 1, b), 0) + n
    out_used, in_used = {}, {}
    ribbons = []
    for li, a, b, n in sorted(agg["edges"], key=lambda e: (e[0], e[1], e[2])):
        sy, sh = nodes[(li, a)]
        ty, th = nodes[(li + 1, b)]
        s0 = sy + sh * out_used.get((li, a), 0) / out_tot[(li, a)]
        s1 = s0 + sh * n / out_tot[(li, a)]
        t0 = ty + th * in_used.get((li + 1, b), 0) / in_tot[(li + 1, b)]
        t1 = t0 + th * n / in_tot[(li + 1, b)]
        out_used[(li, a)] = out_used.get((li, a), 0) + n
        in_used[(li + 1, b)] = in_used.get((li + 1, b), 0) + n
        ribbons.append((li, a, b, s0, s1, t0, t1))
    return nodes, ribbons


def figure_overview(agg: dict, longest: list[tuple[int, int]], path: Path) -> None:
    nodes, ribbons = sankey_geometry(agg)
    cols = [SHEEP_C, WOLF_C, "#a5d8ff", "#ffc9a8"]
    fig, ax = plt.subplots(figsize=(14, 6.2), facecolor=BG)
    ax.set_facecolor(BG)
    w = 0.32
    for li, a, _b, s0, s1, t0, t1 in ribbons:
        x0, x1 = li + w, li + 1
        xs = np.linspace(x0, x1, 20)
        f = (1 - np.cos(np.linspace(0, np.pi, 20))) / 2
        top = s0 + (t0 - s0) * f
        bot = s1 + (t1 - s1) * f
        ax.add_patch(Polygon(np.c_[np.r_[xs, xs[::-1]], np.r_[top, bot[::-1]]], color=cols[a], alpha=0.35, lw=0))
    for (li, c), (y, h) in nodes.items():
        ax.add_patch(plt.Rectangle((li, y), w, h, color=cols[c], lw=0))
    # najdłuższa idealna partia przez środki kubełków
    px = [li + w / 2 for li, _ in longest]
    py = [nodes[(li, c)][0] + nodes[(li, c)][1] / 2 for li, c in longest]
    ax.plot(px, py, color="white", lw=1.6, alpha=0.9, label=f"najdłuższa idealna partia ({len(longest) - 1} półruchy)")
    ax.annotate(
        "",
        xy=(g.N_LAYERS - 0.5, 1.06),
        xytext=(0, 1.06),
        arrowprops={"arrowstyle": "->", "color": "#ffd43b", "lw": 1.6},
        annotation_clip=False,
    )
    ax.text(
        g.N_LAYERS / 2,
        1.035,
        "owce idą tylko do przodu, więc P rośnie: każda partia kończy się najpóźniej po 57 półruchach",
        color="#ffd43b",
        ha="center",
        fontsize=11,
    )
    ax.set_xlim(-0.5, g.N_LAYERS + 0.5)
    ax.set_ylim(1.08, -0.02)
    ax.set_xticks(range(0, g.N_LAYERS, 4), [str(v // 2) for v in range(0, g.N_LAYERS, 4)], color="#aeb6c2")
    ax.set_xlabel(
        "postęp gry: suma wierszy owiec P (dwie kolumny na wartość: wilk na ruchu, owce na ruchu)", color="#aeb6c2"
    )
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    for c, name in enumerate(g.CLASS_NAMES):
        ax.plot([], [], "s", color=cols[c], ms=10, label=name)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, labelcolor="#f1f3f5", ncol=5, fontsize=10)
    ax.set_title(
        "Przegląd grafu gry: wszystkie osiągalne pozycje i przejścia (wysokość ∝ √liczby pozycji)",
        color="#f1f3f5",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=BG)
    plt.close(fig)


def _strategy_axes(ax, lay: np.ndarray, title: str) -> None:
    ax.set_xlim(lay.min() - 1, lay.max() + 1)
    ax.set_ylim(1.03, -0.03)
    ax.set_yticks([])
    ax.set_xlabel("warstwa (2 × suma wierszy owiec + strona na ruchu)", color="#aeb6c2")
    ax.tick_params(colors="#aeb6c2")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False, labelcolor="#f1f3f5", ncol=4, fontsize=11)
    ax.set_title(title, color="#f1f3f5", fontsize=14)


def figure_strategy(sol, sub: dict, path: Path) -> None:
    """Strategia idealnych owiec (tylko węzły i krawędzie grafu idealnego)."""
    lay = np.array(sub["layer"])
    y = np.array(sub["y"])
    idx = np.array(sub["nodes"])
    on = (np.array(sub["nflags"]) & 1) > 0
    fig, ax = plt.subplots(figsize=(14, 6.4), facecolor=BG)
    ax.set_facecolor(BG)
    segs_s, segs_w = [], []
    for a, b, f in sub["edges"]:
        if f & 1:
            (segs_s if idx[a] % 2 == ws.SHEEP else segs_w).append([(lay[a], y[a]), (lay[b], y[b])])
    ax.add_collection(LineCollection(segs_w, colors=WOLF_C, linewidths=0.5, alpha=0.35))
    ax.add_collection(LineCollection(segs_s, colors=SHEEP_C, linewidths=0.9, alpha=0.8))
    term = sol.depth[idx] == 0
    sheep_turn = idx % 2 == ws.SHEEP
    m1, m2, m3 = on & ~term & sheep_turn, on & ~term & ~sheep_turn, on & term
    ax.scatter(lay[m1], y[m1], s=6, c=SHEEP_C, label="owce na ruchu (jeden ruch strategii)")
    ax.scatter(lay[m2], y[m2], s=6, c=WOLF_C, label="wilk na ruchu (wszystkie odpowiedzi)")
    ax.scatter(lay[m3], y[m3], s=26, c="white", marker="X", label="koniec: wilk zamknięty")
    st = sub["starts"]
    ax.scatter(lay[st], y[st], s=90, facecolors="none", edgecolors="#ffd43b", linewidths=2, label="start")
    n_ideal = int(on.sum())
    n_edges = sum(1 for e in sub["edges"] if e[2] & 1)
    _strategy_axes(
        ax,
        lay[on],
        f"Strategia owiec ze startu domyślnego: {n_ideal} pozycji, {n_edges} przejść; "
        "każda ścieżka kończy się wygraną owiec",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=BG)
    plt.close(fig)


def figure_net_strategy(sol, sub: dict, path: Path) -> None:
    """Strategia sieci RL za owce na tle strategii idealnej: wspólne, inne wygrywające i tracące ruchy."""
    lay = np.array(sub["layer"])
    y = np.array(sub["y"])
    idx = np.array(sub["nodes"])
    nf = np.array(sub["nflags"])
    fig, ax = plt.subplots(figsize=(14, 6.4), facecolor=BG)
    ax.set_facecolor(BG)
    groups: dict[str, list] = {"ideal": [], "wolf": [], "same": [], "other": [], "lose": []}
    for a, b, f in sub["edges"]:
        seg = [(lay[a], y[a]), (lay[b], y[b])]
        if not f & 2:
            groups["ideal"].append(seg)
        elif idx[a] % 2 != ws.SHEEP:
            groups["wolf"].append(seg)
        else:
            groups["lose" if f & 8 else "other" if f & 4 else "same"].append(seg)
    ax.add_collection(LineCollection(groups["ideal"], colors="#5c6370", linewidths=0.5, alpha=0.5))
    ax.add_collection(LineCollection(groups["wolf"], colors=WOLF_C, linewidths=0.4, alpha=0.3))
    ax.add_collection(LineCollection(groups["same"], colors=SHEEP_C, linewidths=0.9, alpha=0.9))
    ax.add_collection(LineCollection(groups["other"], colors="#ffd43b", linewidths=0.9, alpha=0.9))
    ax.add_collection(LineCollection(groups["lose"], colors="#ff4d4d", linewidths=3))
    st = sub["stats"]
    ax.plot([], [], color="#5c6370", label="tylko strategia idealna")
    ax.plot([], [], color=SHEEP_C, label=f"sieć gra ruch idealny ({st['net_same_as_ideal']})")
    ax.plot([], [], color="#ffd43b", label=f"sieć gra inny ruch, nadal wygrywa ({st['net_other_but_wins']})")
    ax.plot([], [], color="#ff4d4d", lw=3, label=f"sieć traci wygraną ({st['net_loses_win']})")
    lost = (nf & 4) > 0
    ax.scatter(lay[lost], y[lost], s=60, c="#ff4d4d", marker="o", zorder=3)
    _strategy_axes(
        ax,
        lay,
        f"Strategia sieci RL za owce przeciw każdemu wilkowi (start domyślny): {st['net_nodes']} pozycji "
        f"do utraty wygranej, wspólnych z idealną {st['common_nodes']}",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=BG)
    plt.close(fig)


def figure_funnel(funnel: list[dict], path: Path) -> None:
    """Lejek policzalności: skala logarytmiczna, od największej liczby do najmniejszej."""
    rows = [r for r in funnel if r.get("n")]
    fig, ax = plt.subplots(figsize=(12, 0.55 * len(rows) + 1.2), facecolor=BG)
    ax.set_facecolor(BG)
    ys = np.arange(len(rows))
    vals = np.array([r["n"] for r in rows], dtype=float)
    ax.barh(ys, np.log10(vals), color=SHEEP_C, height=0.62)
    for k, r in enumerate(rows):
        ax.text(np.log10(vals[k]) + 0.08, k, f"{r['n']:,}".replace(",", " "), va="center", color="#f1f3f5", fontsize=11)
    ax.set_yticks(ys, [r["label"] for r in rows], color="#f1f3f5", fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, np.log10(vals.max()) + 1.3)
    ax.set_xticks(range(0, 9), [f"10^{k}" for k in range(9)], color="#aeb6c2")
    ax.set_xlabel("liczba pozycji (skala logarytmiczna)", color="#aeb6c2")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(
        "Gra jest skończona i policzalna: od wszystkich ustawień do pozycji, które widzi sieć", color="#f1f3f5"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=BG)
    plt.close(fig)


def funnel_rows(c: dict) -> list[dict]:
    """Lejek policzalności; liczby z danych, kolejność od największej do najmniejszej."""
    rows = [
        {
            "key": "all64",
            "label": "ustawienia na 64 polach",
            "n": c["all64"],
            "text": "4 owce i wilk na różnych polach całej szachownicy, razem ze stroną na ruchu.",
        },
        {
            "key": "index",
            "label": "na 32 ciemnych polach",
            "n": c["index"],
            "text": "Pionki chodzą tylko po ciemnych polach; tyle liczb ma indeks stanu (łącznie z wilkiem na owcy).",
        },
        {
            "key": "legal",
            "label": "legalne",
            "n": c["legal"],
            "text": "Wilk nie stoi na polu zajętym przez owcę. Solver ocenił każdą z tych pozycji.",
        },
        {
            "key": "reachable",
            "label": "osiągalne z 8 startów",
            "n": c["reachable"],
            "text": "Pozycje, do których prowadzi jakakolwiek partia; to punkty na poziomie B.",
        },
        {
            "key": "seen_sup",
            "label": "zbiór treningowy sieci nadzorowanej",
            "n": c["seen_sup"],
            "text": "80% osiągalnych pozycji nieterminalnych, każda z wynikiem od solvera.",
        },
        {
            "key": "seen_rl",
            "label": "widziane przez sieć RL w treningu",
            "n": c["seen_rl"],
            "text": "Pozycje z partii samouczenia (1,5 mln partii); sieć nie widziała wyników solvera.",
        },
        {
            "key": "decision",
            "label": "decyzyjne",
            "n": c["decision"],
            "text": "Strona na ruchu wygrywa, ale co najmniej jeden ruch traci wygraną.",
        },
        {
            "key": "terminal",
            "label": "końcowe",
            "n": c["terminal"],
            "text": "Wilk zamknięty albo przeszedł do wiersza owiec.",
        },
        {
            "key": "critical",
            "label": "krytyczne",
            "n": c["critical"],
            "text": "Dokładnie jeden ruch zachowuje wygraną; tu sieć musi trafić jedyny ruch.",
        },
        {
            "key": "ideal_sub",
            "label": "podgraf idealnej gry (poziom C)",
            "n": c["ideal_sub"],
            "text": "Owce grają jeden ruch optymalny, wilk wszystkie ruchy; to wystarcza do wygranej z każdego startu.",
        },
        {
            "key": "ideal",
            "label": "8 idealnych partii",
            "n": c["ideal"],
            "text": "Obie strony grają optymalnie z każdego z 8 startów.",
        },
    ]
    return sorted(rows, key=lambda r: -r["n"])


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    sol = load_solution()
    model, info = rl_model()
    idx, layer, offsets = g.ordered_points(sol)
    starts = wv.all_starts()
    start_idx = {ws.state_index(s) for s in starts}
    types = g.position_types(sol, idx)
    err = rl_errors(sol, idx, model)
    visited = rl_visited(info)
    train = np.zeros(ws.N_STATES, dtype=bool)
    train[wv.load_split(sol)["train"]] = True
    ideal_paths = [[ws.state_index(s) for s in sol.ideal_game(st)] for st in starts]
    flags = np.zeros(len(idx), dtype=np.uint8)
    flags |= np.isin(idx, list(start_idx)).astype(np.uint8) * 1
    flags |= (sol.depth[idx] == 0).astype(np.uint8) * 2
    flags |= (types >= 3).astype(np.uint8) * 4
    flags |= err.astype(np.uint8) * 8
    flags |= np.isin(idx, [i for p in ideal_paths for i in p]).astype(np.uint8) * 16
    flags |= visited[idx].astype(np.uint8) * 32
    flags |= train[idx].astype(np.uint8) * 64
    flags |= (types == 4).astype(np.uint8) * 128
    idx.astype("<u4").tofile(OUT / "graph_points.bin")
    flags.tofile(OUT / "graph_flags.bin")

    agg = g.aggregate(sol)
    default = [ws.initial_state()]
    sub1 = layout(g.compare_with_net(sol, default, model), default)
    sub8 = layout(g.compare_with_net(sol, starts, model), starts)
    wolf1 = layout(g.wolf_net_subgraph(sol, default, model), default)
    counts = np.diff(offsets)
    dec, crit = types >= 3, types == 4
    in_ideal = np.isin(idx, sub8["nodes"]) & (
        np.isin(idx, [n for n, f in zip(sub8["nodes"], sub8["nflags"], strict=True) if f & 1])
    )
    c = {
        "all64": 64 * 63 * 62 * 61 * 60 // 24 * 2,
        "index": int(ws.N_STATES),
        "legal": int(sol.possible.sum()),
        "reachable": int(len(idx)),
        "terminal": int((flags & 2 > 0).sum()),
        "decision": int(dec.sum()),
        "critical": int(crit.sum()),
        "rl_errors": int(err.sum()),
        "rl_decision_ok": int((dec & ~err).sum()),
        "rl_critical_ok": int((crit & ~err).sum()),
        "ideal_sub": int(sub8["stats"]["ideal_nodes"]),
        "ideal_sub_decision": int((dec & in_ideal).sum()),
        "ideal_sub_critical": int((crit & in_ideal).sum()),
        "ideal_sub_rl_errors": int((err & in_ideal).sum()),
        "ideal": int((flags & 16 > 0).sum()),
        "seen_rl": int(visited[idx].sum()),
        "seen_sup": int(train[idx].sum()),
        "types": {name: int((types == k).sum()) for k, name in enumerate(g.TYPE_NAMES)},
    }
    funnel = funnel_rows(c)
    longest = max(ideal_paths, key=len)
    cls = g.point_class(sol, np.array(longest, dtype=np.int64))
    longest_cells = [
        (int(li), int(k)) for li, k in zip(g.layer_of(np.array(longest, dtype=np.int64)), cls, strict=True)
    ]
    meta = {
        "n": int(len(idx)),
        "layers": g.N_LAYERS,
        "offsets": [int(v) for v in offsets],
        "max_count": int(counts.max()),
        "sort": "warstwa, potem zwycięzca (owce u góry), wiersz wilka od 7 do 0, półruchy do końca",
        "aggregate": agg,
        "classes": g.CLASS_NAMES,
        "types": g.TYPE_NAMES,
        "type_text": g.TYPE_TEXT,
        "strategy": {"default": sub1, "all": sub8, "wolfnet": wolf1},
        "ideal_paths": ideal_paths,
        "longest_ideal": ideal_paths.index(longest),
        "starts": [ws.state_index(s) for s in starts],
        "counts": c,
        "funnel": funnel,
        "rl_player": info["name"],
    }
    (OUT / "graph_meta.json").write_text(json.dumps(meta, separators=(",", ":"), ensure_ascii=False))
    figure_overview(agg, longest_cells, FIG / "graf_przeglad.png")
    figure_strategy(sol, sub1, FIG / "graf_strategia.png")
    figure_net_strategy(sol, sub1, FIG / "graf_strategia_sieci.png")
    figure_funnel(funnel, FIG / "graf_policzalnosc.png")
    summary = {
        "points": meta["n"],
        "transitions": agg["transitions"],
        "overview_nodes": len(agg["nodes"]),
        "overview_edges": len(agg["edges"]),
        "longest_ideal_plies": len(longest) - 1,
        "strategy_default": sub1["stats"],
        "strategy_all": sub8["stats"],
        "wolf_net_default": wolf1["stats"],
        "counts": c,
        "sizes": {p.name: p.stat().st_size for p in sorted(OUT.glob("graph_*"))},
    }
    (DATA_DIR / "ws_graph.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False), f"({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
