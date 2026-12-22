"""Generuje szkic sprawozdania ``docs/sprawozdanie.md`` i rysunki ``docs/figures/*.png``.

Wszystkie liczby w tekście pochodzą z plików JSON w ``data/`` (wyniki skryptów),
więc tekst nie rozjedzie się z wynikami po ponownym przeliczeniu. Rysunki są
wycinane z wykonanych notebooków (komórki rozpoznawane po fragmencie kodu).

    uv run python scripts/make_report.py
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import nbformat

from wilk.wolfsheep_solve import DATA_DIR

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FIG = DOCS / "figures"

# (notebook, fragment kodu komórki, plik, podpis); notebook None: rysunek z scripts/export_graph.py
FIGURES = [
    ("01_siec_od_zera", "XOR: spadek straty", "xor_strata.png", "XOR: spadek straty BCE dla Adama i SGD z momentum."),
    ("01_siec_od_zera", "XOR: granica decyzyjna", "xor_granica.png", "XOR: granica decyzyjna sieci 2, 8, 1."),
    (
        "02_kolko_i_krzyzyk",
        "strata na podziale 80/20",
        "ttt_strata.png",
        "Kółko i krzyżyk: strata treningowa i walidacyjna przy podziale 80/20.",
    ),
    (
        "02_kolko_i_krzyzyk",
        "def mapa(",
        "ttt_mapa.png",
        "Kółko i krzyżyk: oceny ruchów przez sieć (z lewej) i przez minimax (z prawej).",
    ),
    (
        "03_wilk_i_owce_rozwiazanie",
        "Pozycja startowa (wilk w rogu)",
        "wo_plansza.png",
        "Pozycja startowa (przerywane okręgi: inne pola startowe wilka) i numeracja ciemnych pól.",
    ),
    (
        "03_wilk_i_owce_rozwiazanie",
        "Rozkład głębokości",
        "wo_glebokosc.png",
        "Rozkład liczby półruchów do końca przy idealnej grze, osobno według zwycięzcy.",
    ),
    (
        "03_wilk_i_owce_rozwiazanie",
        "partia = sol.ideal_game",
        "wo_idealna_partia.png",
        "Idealna partia ze startu domyślnego, co czwarty półruch.",
    ),
    (
        None,
        None,
        "graf_policzalnosc.png",
        "Policzalność gry: od wszystkich ustawień pionków do pozycji widzianych przez sieci (skala logarytmiczna).",
    ),
    (
        None,
        None,
        "graf_przeglad.png",
        "Przegląd grafu gry: warstwy według sumy wierszy owiec P, kubełki według wyniku, najdłuższa idealna partia.",
    ),
    (
        None,
        None,
        "graf_strategia.png",
        "Strategia idealnych owiec ze startu domyślnego: owce jeden ruch optymalny, wilk wszystkie ruchy.",
    ),
    (
        "04_wilk_i_owce_nadzorowane",
        "strata walidacyjna (z wagami wariantu)",
        "nadz_trening.png",
        "Uczenie nadzorowane: strata walidacyjna dla celów A i B oraz trzech trybów wag.",
    ),
    (
        "04_wilk_i_owce_nadzorowane",
        "część stanów w treningu",
        "nadz_uogolnianie.png",
        "Uogólnianie: utrzymanie wygranej na teście i wygrane owiec w partiach w zależności od ilości danych.",
    ),
    (
        "04_wilk_i_owce_nadzorowane",
        'bledy = WYNIKI["errors"]',
        "nadz_bledy.png",
        "Przykłady błędnych ruchów sieci nadzorowanej (strzałka) w testowych pozycjach owiec.",
    ),
    (
        "05_wilk_i_owce_przeszukiwanie",
        "głębokość przeszukiwania $d$",
        "przeszukiwanie.png",
        "Sieć z przeszukiwaniem: wygrane owiec z idealnym wilkiem i czas ruchu w zależności od głębokości.",
    ),
    ("06_wilk_i_owce_rl", 'pola = [("keep_win_sheep"', "rl_krzywe.png", "Krzywe uczenia TD(λ) przez self-play."),
    (
        "06_wilk_i_owce_rl",
        "partia = [ws.index_to_state",
        "rl_partia.png",
        "Sieć RL (owce) przeciw idealnemu deterministycznemu wilkowi.",
    ),
    (
        None,
        None,
        "graf_strategia_sieci.png",
        "Strategia sieci RL za owce przeciw każdemu wilkowi na tle strategii idealnej (start domyślny).",
    ),
]


def extract_figures() -> dict[str, tuple[int, str, str]]:
    FIG.mkdir(parents=True, exist_ok=True)
    out = {}
    for k, (nb_name, fragment, fname, caption) in enumerate(FIGURES, 1):
        if nb_name is None:
            if not (FIG / fname).exists():
                raise SystemExit(f"brak {fname}: najpierw uv run python scripts/export_graph.py")
            out[fname] = (k, fname, caption)
            continue
        nb = nbformat.read(ROOT / "notebooks" / f"{nb_name}.ipynb", 4)
        cell = next(c for c in nb.cells if c.cell_type == "code" and fragment in c.source)
        png = next(o["data"]["image/png"] for o in cell.outputs if "image/png" in o.get("data", {}))
        (FIG / fname).write_bytes(base64.b64decode(png))
        out[fname] = (k, fname, caption)
    return out


def load(name: str) -> dict:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


# --- formatowanie liczb po polsku ------------------------------------------------


def pc(x: float, n: int = 1) -> str:
    return f"{100 * x:.{n}f}".replace(".", ",") + "%"


def fl(x: float, n: int = 2) -> str:
    return f"{x:.{n}f}".replace(".", ",")


def it(n: int) -> str:
    return f"{int(n):,}".replace(",", " ")


def sci(x: float) -> str:
    m, e = f"{x:.1e}".split("e")
    return f"{m.replace('.', ',')}·10^{int(e)}"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def main() -> None:
    figs = extract_figures()

    def fig(fname: str) -> str:
        k, f, caption = figs[fname]
        return f"![Rysunek {k}. {caption}](figures/{f})\n\n*Rysunek {k}. {caption}*"

    b, sup, srch, ver, tdr, fin = (
        load(n)
        for n in (
            "basics.json",
            "ws_supervised.json",
            "ws_search.json",
            "ws_verify.json",
            "ws_td.json",
            "ws_final.json",
        )
    )
    nn, ttt, wo, err = b["nn"], b["ttt"], b["ws"], b["errors"]
    par = load("ws_parity.json")
    gr = load("ws_graph.json")
    tr = load("ws_tree.json")
    tf = tr["filters_default"]
    gc, gd, g8, gw = gr["counts"], gr["strategy_default"], gr["strategy_all"], gr["wolf_net_default"]
    seeds = load("ws_td_seeds.json")
    gen = load("ws_generalization.json")
    gcnt = gen["counts"]
    gkw = {(r["net"], r["group"], r["depth"]): r for r in gen["keep_win"]}
    gname = {"A": "A: widziane w treningu", "B": "B: osiągalne, niewidziane", "C": "C: nieosiągalne ze startów"}
    ood_rows = [
        [
            "RL" if net == "rl" else "nadzorowana",
            gname[grp],
            d,
            pc(gkw[(net, grp, d)]["keep_sheep"]),
            pc(gkw[(net, grp, d)]["keep_sheep_critical"]),
            pc(gkw[(net, grp, d)]["keep_wolf"]),
        ]
        for net in ("rl", "sup")
        for grp in ("A", "B", "C")
        for d in (1, 3)
    ]
    gg = gen["games"]
    gplayer = {"rl_d1": "sieć RL, d = 1", "rl_d3": "sieć RL, d = 3", "sup_d3": "sieć nadzorowana, d = 3"}
    ggroup = {"C": "C: nieosiągalne", "B_rl": "B: niewidziane przez RL"}
    gen_game_rows = [
        [
            gplayer[p],
            ggroup[grp],
            f"{gg[f'{p}_{grp}']['losses']}/{it(gg[f'{p}_{grp}']['games'])}",
            f"{pc(gg[f'{p}_{grp}']['ci'][0])} do {pc(gg[f'{p}_{grp}']['ci'][1])}",
        ]
        for p in ("rl_d1", "rl_d3", "sup_d3")
        for grp in ("C", "B_rl")
    ]
    cust = [c for c in gen["custom_starts"] if "rl_d1" in c and not c["standard"]]
    cust_rl = sum(c["rl_d1"]["losses"] for c in cust)
    cust_sup = sum(c["sup_d3"]["losses"] for c in cust)
    cust_games = sum(c["rl_d1"]["games"] for c in cust)
    cust_worst = max(cust, key=lambda c: c["rl_d1"]["losses"])
    cust_bad = sum(c["rl_d1"]["losses"] > 0 for c in cust)
    pg = par["games"]
    pkw = {x["depth"]: x["keep_win_sheep"] for x in pg["by_depth"]}
    s0, s7 = seeds["summary"]["0"], seeds["summary"]["0.7"]
    seed_rows = [
        [
            ("λ = 0" if t in ("lam0", "lam0_s1", "lam0_s2") else "λ = 0,7"),
            r["seed"],
            pc(r["keep_win_sheep"]),
            f"{r['losses_d1']}/{it(seeds['games'])}",
            f"{r['losses_d3']}/{it(seeds['games'])}",
        ]
        for t, r in seeds["runs"].items()
    ]
    V = sup["variants"]
    EPS = (0.05, 0.1, 0.3)

    def eps_str(r: dict, games: int) -> str:
        return " / ".join(pc(r[f"wolf_vs_eps_{e}"] / games) for e in EPS)

    # --- tabele -------------------------------------------------------------------
    ttt_rows = [[r["przeciwnik"], r["gra jako"], r["wygrane"], r["remisy"], r["przegrane"]] for r in ttt["matches"]]
    var_rows = []
    for name, v in V.items():
        t = v["test"]
        var_rows.append(
            [
                name,
                pc(t["sign_acc_winner_wolf"]),
                pc(t["sign_acc_winner_sheep"]),
                pc(t["sign_acc_balanced"]),
                pc(t["keep_win_wolf"], 2),
                pc(t["keep_win_sheep"], 2),
                pc(t["keep_win_sheep_decision"], 2),
            ]
        )
    rt = sup["random_test"]
    var_rows.append(
        [
            "losowy",
            "50%",
            "50%",
            "50%",
            pc(rt["keep_win_wolf"], 2),
            pc(rt["keep_win_sheep"], 2),
            pc(rt["keep_win_sheep_decision"], 2),
        ]
    )
    match_rows = []
    for name in V:
        det = next(
            r for r in sup["matches"] if r["sheep"] == f"sieć {name}" and r["wolf"] == "idealny deterministyczny"
        )
        rnd = next(r for r in sup["matches"] if r["sheep"] == f"sieć {name}" and r["wolf"] == "idealny losowy")
        match_rows.append([name, f"{det['sheep_wins']}/8", f"{rnd['sheep_wins']}/{rnd['games']}"])
    gen_rows = [
        [
            pc(g["fraction"], 1 if g["fraction"] < 0.01 else 0),
            it(g["n_train"]),
            pc(g["test"]["keep_win_sheep"]),
            f"{g['sheep_vs_ideal_wolf']['sheep_wins']}/{g['sheep_vs_ideal_wolf']['games']}",
        ]
        for g in sup["general"]
    ]
    size_rows = [
        [
            " → ".join(map(str, s["hidden"])).replace(" → ", ", "),
            it(s["n_params"]),
            pc(s["test"]["keep_win_sheep"], 2),
            f"{s['sheep_vs_ideal_wolf']['sheep_wins']}/{s['sheep_vs_ideal_wolf']['games']}",
        ]
        for s in sup["size"]
    ]
    tune_rows = [
        [
            n,
            pc(v["val"]["keep_win_sheep"], 2),
            pc(v["test"]["keep_win_sheep"], 2),
            f"{v['matches']['sheep_vs_det']}/8",
            f"{v['matches']['sheep_vs_ideal']}/{v['matches']['games']}",
        ]
        for n, v in srch["tune"]["variants"].items()
    ]
    search_rows = [
        [
            r["model"].split(" ")[0],
            r["depth"],
            pc(r["keep_win_sheep"], 2),
            f"{r['sheep_vs_det']}/8",
            f"{r['sheep_vs_ideal']}/{r['games']}",
            fl(r["ms_per_move"]),
        ]
        for r in srch["search"]
    ]
    ver_rows = [
        [
            r["model"].split(" ")[0],
            r["depth"],
            f"{r['losses']}/{it(r['games'])}",
            f"od {pc(r['ci95'][0], 3)} do {pc(r['ci95'][1], 3)}",
        ]
        for r in ver
    ]
    tags = {"lam0": "λ = 0", "lam0.7": "λ = 0,7", "lam1": "λ = 1", "lam0.7_nocut": "λ = 0,7 bez ucinania"}
    rl_rows = []
    for t, r in tdr["runs"].items():
        f = r["final_d1"]
        rl_rows.append(
            [
                tags[t],
                pc(r["val"]["keep_win_sheep"]),
                pc(f["keep_win_sheep"]),
                pc(f["keep_win_wolf"], 2),
                f"{f['sheep_vs_det']}/8",
                f"{f['sheep_vs_ideal']}/{f['n_sheep']}",
                pc(r["final_curve_point"]["coverage_decision"]),
            ]
        )
    rlv = {r["tag"]: r for r in tdr["verify"]}
    rlv_rows = [
        [
            tags[t],
            f"{r['losses_d1']}/{it(r['games'])}",
            f"od {pc(r['ci95_d1'][0], 3)} do {pc(r['ci95_d1'][1], 3)}",
            f"{r['full_d3']['sheep_vs_ideal']}/{r['full_d3']['n_sheep']}",
        ]
        for t, r in rlv.items()
    ]
    cmp_rows = []
    for r in tdr["comparison"]:
        cmp_rows.append(
            [
                r["model"].replace("RL TD(λ) lam", "RL λ = ") if r["model"].startswith("RL") else r["model"],
                r["depth"],
                pc(r["keep_win_sheep"]),
                pc(r["keep_win_wolf"]),
                f"{r['sheep_vs_det']}/8",
                f"{r['sheep_vs_ideal']}/{r['n_sheep']}",
                eps_str(r, r["n_wolf"]),
                f"{r['train_seconds']:.0f} s" if r["train_seconds"] else "brak",
            ]
        )
    a_rows = [
        [r["name"], r["depth"], f"{r['losses']}/{it(r['games'])}", f"{r['wolf_vs_eps_0.05']}/{r['wolf_games']}"]
        for r in fin["table_a"]
    ]
    b_rows = [
        [
            r["role"],
            f"{r['name']}, d = {r['depth']}",
            f"{r['losses']}/{it(r['games'])}",
            f"od {pc(r['ci95'][0], 3)} do {pc(r['ci95'][1], 3)}",
            f"{r['sheep_vs_det']}/8",
            eps_str(r, r["wolf_games"]),
        ]
        for r in fin["table_b"]
    ]
    winner = next(r for r in fin["table_b"] if r["role"] == "zwycięzca")

    best_rl = tdr["best"]
    best_rl_run = tdr["runs"][best_rl]
    lam0 = tdr["runs"]["lam0"]
    sup_final = srch["tune"]["final"]
    bp = V["B_path"]
    bn = V["B_none"]
    an = V["A_none"]
    bn_rnd = next(r for r in sup["matches"] if r["sheep"] == "sieć B_none" and r["wolf"] == "idealny losowy")
    bp_rnd = next(r for r in sup["matches"] if r["sheep"] == "sieć B_path" and r["wolf"] == "idealny losowy")
    ideal_eps = {
        r["sheep"]: r for r in sup["matches"] if r["wolf"] == "idealny losowy" and r["sheep"].startswith("idealne, ε")
    }
    ideal05 = ideal_eps["idealne, ε=0.05"]
    srch_fin = {r["depth"]: r for r in srch["search"] if "finalny" in r["model"]}
    srch_none = {r["depth"]: r for r in srch["search"] if "B_none" in r["model"]}
    bn_d3 = next(r for r in tdr["comparison"] if r["model"] == "nadzorowany B_none" and r["depth"] == 3)
    nocut = tdr["runs"]["lam0.7_nocut"]["final_d1"]
    n_sheep_starts = sum(s["winner"] == "owce" for s in wo["starts"])
    lam0_d1 = lam0["final_d1"]
    n_train = sup["split"]["train"]

    text = f"""# Wilk i owce: sieć neuronowa od zera, uczenie nadzorowane i uczenie ze wzmocnieniem

**Autor:** [DO UZUPEŁNIENIA: imię i nazwisko, numer albumu]
**Uczelnia, kierunek:** [DO UZUPEŁNIENIA]
**Przedmiot i prowadzący:** [DO UZUPEŁNIENIA]
**Data:** [DO UZUPEŁNIENIA]

> Szkic wygenerowany skryptem `scripts/make_report.py`. Wszystkie liczby pochodzą z plików JSON w katalogu `data/`, a rysunki z wykonanych notebooków.

## Streszczenie

Zbudowaliśmy od zera, w samym NumPy, bibliotekę sieci neuronowych (warstwy, propagacja wsteczna, funkcje straty, SGD i Adam) i użyliśmy jej do nauczenia sieci gry w wilka i owce. Grę rozwiązaliśmy całkowicie analizą wsteczną ({it(wo["legal"])} legalnych stanów), co dało idealnego przeciwnika i sędziego do oceny. Porównaliśmy dwa sposoby uczenia sieci wartości: nadzorowane (cele z rozwiązania gry) i ze wzmocnieniem (self-play z TD(λ), bez żadnej wiedzy z rozwiązania). Główny wynik: **uczenie nadzorowane daje lepsze oceny losowych pozycji, a uczenie ze wzmocnieniem lepszą grę**. Sieć nadzorowana utrzymuje wygraną owiec w {pc(bp["test"]["keep_win_sheep"], 2)} losowych pozycji testowych, ale bez przeszukiwania przegrywa część partii z idealnym wilkiem. Sieć TD(0) ma na tych samych pozycjach tylko {pc(lam0_d1["keep_win_sheep"])}, a w {it(rlv["lam0"]["games"])} partiach z idealnym wilkiem nie przegrała ani razu (w najlepszym z trzech ziaren; wyniki RL bez przeszukiwania mocno zależą od ziarna, a λ = 0,7 z przeszukiwaniem na 3 półruchy nie przegrało w żadnym z trzech). Przyczyną jest rozkład danych: o wyniku partii decydują rzadkie pozycje na ścieżce poprawnej gry, a self-play ogląda właśnie je. Finalny gracz został wybrany na partiach: sieć {winner["name"]} bez przeszukiwania przegrała {winner["losses"]} z {it(winner["games"])} partii raportowych.

## 1. Wstęp i cel

Wilk i owce to gra dwuosobowa na ciemnych polach szachownicy: cztery owce próbują zamknąć wilka, wilk próbuje przedostać się przez ich linię. Gra jest na tyle mała, że da się ją rozwiązać całkowicie, a na tyle duża (ponad dwa miliony stanów), że zapamiętanie wszystkich pozycji przez sieć nie jest oczywiste. To dobre pole do porównania metod uczenia, bo dla każdej decyzji sieci znamy prawdziwą odpowiedź.

Cele projektu:

1. napisać bibliotekę sieci neuronowych od zera w NumPy, bez PyTorcha, TensorFlow i scikit-learn, i sprawdzić jej poprawność;
2. na małej grze (kółko i krzyżyk) przećwiczyć cały schemat: idealne rozwiązanie, sieć wartości, wybór ruchu, pomiar względem idealnej gry;
3. rozwiązać wilka i owce i nauczyć sieć gry dwoma sposobami, nadzorowanie i przez self-play, a następnie je porównać;
4. udostępnić grę z siecią w Jupyterze (ipywidgets).

Cały kod, testy, notebooki i skrypty odtwarzające wyniki są w repozytorium projektu (opis w `README.md`).

## 2. Podstawy teoretyczne

### 2.1. Neuron, warstwa, sieć

Neuron liczy ważoną sumę wejść i przepuszcza ją przez nieliniową funkcję aktywacji: $z = \\mathbf{{w}}^\\top \\mathbf{{x}} + b$, $a = \\varphi(z)$. Warstwa gęsta to wiele neuronów naraz; dla paczki $N$ przykładów zapisanych w wierszach macierzy $X$:

$$Z = XW + \\mathbf{{b}}, \\qquad A = \\varphi(Z).$$

Sieć wielowarstwowa jest złożeniem takich warstw. Używamy trzech aktywacji: ReLU $\\max(0, z)$ o pochodnej $\\mathbb{{1}}[z > 0]$, tangensa hiperbolicznego o pochodnej $1 - \\tanh^2 z$ i sigmoidy $\\sigma(z) = 1/(1 + e^{{-z}})$ o pochodnej $\\sigma(z)(1 - \\sigma(z))$.

Wagi startowe losujemy tak, żeby wariancja sygnału nie rosła ani nie malała z warstwy na warstwę: przed ReLU według He i in. (2015), $W_{{ij}} \\sim \\mathcal{{N}}(0, 2/d_{{in}})$, przed tanh i sigmoidą według Glorota i Bengio (2010), $W_{{ij}} \\sim \\mathcal{{N}}(0, 2/(d_{{in}} + d_{{out}}))$.

### 2.2. Propagacja wsteczna

Gradient straty po wagach liczymy regułą łańcuchową od końca sieci. Każda warstwa dostaje $G = \\partial L / \\partial Y$ i oddaje gradient po swoim wejściu. Dla warstwy gęstej $Y = XW + \\mathbf{{b}}$:

$$\\frac{{\\partial L}}{{\\partial W}} = X^\\top G, \\qquad \\frac{{\\partial L}}{{\\partial \\mathbf{{b}}}} = \\sum_n G_{{n,:}}, \\qquad \\frac{{\\partial L}}{{\\partial X}} = G W^\\top,$$

a dla aktywacji $\\partial L / \\partial Z = G \\odot \\varphi'(Z)$.

### 2.3. Funkcje straty

Błąd średniokwadratowy $L = \\frac{{1}}{{M}} \\sum_i (\\hat{{y}}_i - y_i)^2$ stosujemy do regresji wartości pozycji, binarną entropię krzyżową $L = -\\frac{{1}}{{M}} \\sum_i [y_i \\ln \\hat{{y}}_i + (1 - y_i) \\ln (1 - \\hat{{y}}_i)]$ do klasyfikacji (XOR). Przed logarytmem $\\hat{{y}}$ obcinamy do $[\\varepsilon, 1 - \\varepsilon]$. Obie straty mogą mieć wagi przykładów $w_n$: $L = \\frac{{1}}{{M}} \\sum_i w_{{n(i)}} \\ell_i$; wagi o średniej 1 zachowują skalę straty.

### 2.4. Optymalizacja

SGD z momentum: $v_t = \\mu v_{{t-1}} - \\eta g_t$, $\\theta_t = \\theta_{{t-1}} + v_t$. Adam (Kingma i Ba, 2015) śledzi średnie kroczące gradientu i jego kwadratu, koryguje ich obciążenie i skaluje krok osobno dla każdej wagi:

$$m_t = \\beta_1 m_{{t-1}} + (1 - \\beta_1) g_t, \\quad v_t = \\beta_2 v_{{t-1}} + (1 - \\beta_2) g_t^2, \\quad \\theta_t = \\theta_{{t-1}} - \\eta \\frac{{m_t / (1 - \\beta_1^t)}}{{\\sqrt{{v_t / (1 - \\beta_2^t)}} + \\varepsilon}}.$$

### 2.5. Uczenie nadzorowane a uczenie ze wzmocnieniem

W uczeniu nadzorowanym sieć dostaje pary (wejście, poprawna odpowiedź). W grze oznacza to, że ktoś musi znać wartość każdej pozycji, tu solver. W uczeniu ze wzmocnieniem (Sutton i Barto, 2018) agent sam gra i dostaje tylko nagrodę na końcu partii ($\\pm 1$); musi sam ustalić, które ruchy przyczyniły się do wyniku.

Oba podejścia uczą tu tę samą **funkcję wartości** $V(s)$: oczekiwany wynik z perspektywy strony na ruchu. Ruch wybieramy jednym krokiem przeszukiwania: $m^* = \\arg\\max_m \\bigl(-V(s \\oplus m)\\bigr)$; minus wynika z tego, że po ruchu na ruchu jest przeciwnik (zapis negamax).

### 2.6. TD(λ)

Metoda różnic czasowych TD(0) uczy $V(s_t)$ w stronę oceny następnego stanu, $\\gamma(-V(s_{{t+1}}))$, a metoda Monte Carlo w stronę wyniku całej partii. TD(λ) łączy obie przez λ-zwrot, który w grze dwuosobowej z negamaksem ma postać

$$G_t^\\lambda = \\gamma \\Bigl[(1 - \\lambda)\\bigl(-V(s_{{t+1}})\\bigr) + \\lambda\\bigl(-G_{{t+1}}^\\lambda\\bigr)\\Bigr], \\qquad G_T^\\lambda = r_T = \\pm 1.$$

Dla $\\lambda = 0$ to cel TD(0), dla $\\lambda = 1$ wynik partii. Używamy wersji offline (forward view): λ-zwroty liczymy po każdej partii, co jest równoważne TD(λ) ze śladami uprawnień, gdy wagi zmienia się dopiero po partii (Sutton i Barto, 2018, rozdz. 12). Po ruchach eksploracyjnych ucinamy zwrot, podobnie jak w Q(λ) Watkinsa (1989): w stanie z ruchem losowym bierzemy ocenę najlepszego ruchu zamiast dalszej części partii.

Pomysł, żeby program uczył się gry przez porównywanie własnych ocen w kolejnych pozycjach, pochodzi od Samuela (1959, warcaby). Tesauro (1995) pokazał w programie TD-Gammon, że sieć z jedną warstwą ukrytą ucząca się TD(λ) wyłącznie przez self-play osiąga w tryktraku poziom mistrzowski. Nasz etap RL to ten sam schemat w mniejszej skali.

## 3. Biblioteka `wilk.nn` i jej weryfikacja

Biblioteka (`src/wilk/nn.py`) ma warstwy `Dense`, `ReLU`, `Tanh`, `Sigmoid` z metodami `forward` i `backward`, straty `MSE` i `BinaryCrossEntropy` z wagami przykładów, optymalizatory `SGD` i `Adam`, model `Sequential` (zapis i odczyt wag oraz architektury w `.npz`), funkcje `fit` (epoki), `fit_steps` (zadana liczba kroków z early stopping) i `gradient_check`. Losowość pochodzi wyłącznie z `numpy.random.default_rng`.

**Test gradientu.** Gradient z propagacji wstecznej porównujemy z gradientem numerycznym z różnicy centralnej, $(L(\\theta + \\varepsilon e_i) - L(\\theta - \\varepsilon e_i)) / 2\\varepsilon$, dla sieci 3, 5 (tanh), 4 (ReLU), 1 (sigmoida). Największy błąd względny wyniósł {sci(nn["gc_bce"])} dla BCE i {sci(nn["gc_mse"])} dla MSE, przy progu $10^{{-6}}$. Żeby pokazać, że test wykrywa błędy, celowo zepsuliśmy pochodną tanh ($1 - a$ zamiast $1 - a^2$): błąd w pierwszej warstwie wzrósł do {fl(nn["gc_broken_first_layer"])}, a w ostatniej (za tanh) został na poziomie {sci(nn["gc_broken_last_layer"])}, czyli błąd pojawia się dokładnie tam, gdzie powinien.

**XOR.** Sieć 2, 8 (tanh), 1 (sigmoida) ze stratą BCE rozwiązała XOR w {nn["xor_adam_first_epoch"]} epokach z Adamem ($\\eta = 0{{,}}05$) i w {nn["xor_sgd_first_epoch"]} z SGD z momentum ($\\eta = 0{{,}}5$, $\\mu = 0{{,}}9$); 500 epok trwało odpowiednio {nn["xor_adam_ms_500"]:.0f} ms i {nn["xor_sgd_ms_500"]:.0f} ms.

{fig("xor_strata.png")}

{fig("xor_granica.png")}

Całość jest pokryta testami jednostkowymi (pytest): test gradientu z wagami przykładów i bez, XOR, zapis i odczyt, stabilność sigmoidy i BCE.

## 4. Rozgrzewka: kółko i krzyżyk

Minimax z memoizacją (negamax) rozwiązuje grę w {ttt["solve_ms"]:.0f} ms: {it(ttt["states"])} osiągalnych stanów, z czego {it(ttt["terminal"])} końcowych; wartość pustej planszy to {ttt["empty_value"]} (remis). Stan kodujemy jako 27 wejść (dla każdego pola: moje, przeciwnika, puste) z perspektywy gracza na ruchu, więc jedna sieć gra oboma znakami.

Sieć 27, 64 (ReLU), 32 (ReLU), 1 (tanh) ma {it(ttt["params"])} parametrów i uczy się wartości minimaksu stratą MSE. Przy losowym podziale 80/20 osiąga dokładność wartości {pc(ttt["train_acc"])} na treningu i tylko {pc(ttt["val_acc"])} na walidacji (strata {fl(ttt["train_mse"], 4)} wobec {fl(ttt["val_mse"], 4)}), a mimo to wybiera ruch optymalny w {pc(ttt["split_optimal"])} stanów. Sieć w dużej mierze zapamiętuje pozycje; przy wyborze ruchu liczy się jednak tylko kolejność ocen. Model uczony na wszystkich stanach ({fl(ttt["final_seconds"], 1)} s) wybiera ruch optymalny w {pc(ttt["optimal"])} stanów (gracz losowy: {pc(ttt["random_optimal"])}).

{table(["przeciwnik", "sieć gra jako", "wygrane", "remisy", "przegrane"], ttt_rows)}

Przeciw minimaksowi rozgałęzionemu po wszystkich ruchach optymalnych sieć zremisowała wszystkie {sum(sum(v.values()) for v in ttt["vs_minimax_all"].values())} możliwych partii.

{fig("ttt_strata.png")}

{fig("ttt_mapa.png")}

## 5. Wilk i owce: reguły, reprezentacja i rozwiązanie

**Reguły.** Plansza 8×8, gra tylko na 32 ciemnych polach; wiersz 0 to strona owiec. Cztery owce startują na ciemnych polach wiersza 0, wilk na jednym z czterech ciemnych pól wiersza 7 (domyślnie w rogu). Owca idzie o jedno pole po skosie do przodu, wilk o jedno pole po skosie w dowolną stronę, bez bić. Wilk wygrywa, gdy dojdzie do wiersza 0; strona bez legalnego ruchu przegrywa (owce wygrywają, gdy zamkną wilka). Kto zaczyna, jest parametrem.

**Reprezentacja.** Ciemne pola numerujemy 0 do 31 ($n = 4w + \\lfloor k/2 \\rfloor$). Stan to 32-bitowa maska owiec, pole wilka i strona na ruchu. Zbiór pól owiec numerujemy w kombinatorycznym systemie liczbowym, $k = \\binom{{p_0}}{{1}} + \\binom{{p_1}}{{2}} + \\binom{{p_2}}{{3}} + \\binom{{p_3}}{{4}}$, więc każdy stan ma indeks $(\\text{{wilk}} \\cdot 35960 + k) \\cdot 2 + \\text{{strona}}$, razem {it(wo["n_index"])} indeksów.

**Gra jest skończona.** Każdy ruch owcy zwiększa sumę numerów wierszy owiec $P$ o 1, ruch wilka jej nie zmienia, a $P \\le 28$. Owce muszą ruszać się co drugi półruch, więc partia trwa najwyżej 57 półruchów i nie ma remisów.

**Analiza wsteczna.** Dzieci stanu z owcami na ruchu leżą na poziomie $P + 1$, dzieci stanu z wilkiem na ruchu na tym samym poziomie, ale z owcami na ruchu. Przechodząc poziomy od 28 w dół (w poziomie najpierw owce, potem wilk), zawsze znamy wartości dzieci. Każdy poziom liczymy wektorowo w NumPy. Dla każdego stanu zapisujemy wynik $v = \\pm 1$ (z perspektywy strony na ruchu) i liczbę półruchów do końca $d$ (zwycięzca kończy najszybciej, przegrany broni się najdłużej). Całość z osiągalnością trwa {fl(wo["solve_seconds"], 2)} s. Wynik sprawdziliśmy niezależną, czysto rekurencyjną implementacją po wszystkich stanach osiągalnych (bez rozbieżności), a testy jednostkowe sprawdzają spójność na losowej próbce stanów.

**Statystyki.** Legalnych stanów jest {it(wo["legal"])}, osiągalnych z któregoś startu {it(wo["reachable"])}, w tym {it(wo["reachable_terminal"])} końcowych: {it(wo["end_wolf_home"])} z wilkiem na wierszu 0, {it(wo["end_wolf_blocked"])} z zablokowanym wilkiem i {it(wo["end_sheep_stuck"])} z owcami bez ruchu. W {pc(wo["wolf_share_reachable"])} osiągalnych pozycji nieterminalnych wygrywa wilk: większość pozycji powstaje po błędach owiec. Przy idealnej grze **owce wygrywają z {n_sheep_starts} z {len(wo["starts"])} startów** (cztery pola wilka, każda strona zaczynająca); najdłuższa idealna partia ma {wo["max_depth"]} półruchy.

{fig("wo_plansza.png")}

{fig("wo_glebokosc.png")}

{fig("wo_idealna_partia.png")}

### 5.1. Graf gry i jego policzalność

Pozycje i ruchy tworzą skończony graf skierowany bez cykli. Jeśli warstwą pozycji nazwiemy $2P + s$ ($s = 1$, gdy na ruchu są owce), każdy ruch przenosi grę dokładnie o jedną warstwę w prawo, warstw jest 58, a partia ma najwyżej 57 półruchów. Cały graf da się więc policzyć i narysować (rysunek {figs["graf_policzalnosc.png"][0]}). Wszystkich ustawień czterech owiec i wilka na różnych polach szachownicy, ze stroną na ruchu, jest {it(gc["all64"])}. Na 32 ciemnych polach zostaje {it(gc["index"])} indeksów, legalnych jest {it(gc["legal"])}, a osiągalnych z ośmiu startów {it(gc["reachable"])}. Łączą je {it(gr["transitions"])} przejścia. Różnych partii (ciągów ruchów od startu do końca gry) jest jednak znacznie więcej: programowanie dynamiczne po warstwach ($N(s) = \\sum_c N(c)$, koniec gry liczy się jako 1) daje {sci(tf["all"]["games"])} partii ze startu domyślnego i {sci(tr["all_starts_games"])} ze wszystkich ośmiu startów, a owce wygrywają tylko w {pc(tf["all"]["sheep_wins"] / tf["all"]["games"], 4)} z nich. Gdy owce grają wyłącznie ruchami optymalnymi, a wilk dowolnie, zostaje {sci(tf["ideal_owce"]["games"])} partii i owce wygrywają wszystkie; gdy owcami gra finalna sieć RL, zostaje {sci(tf["net_owce"]["games"])} partii, a owce wygrywają {pc(tf["net_owce"]["sheep_wins"] / tf["net_owce"]["games"])} z nich (wilk, który trafi w słabe miejsca sieci, ma przed sobą wiele dalszych partii). Z osiągalnych pozycji sieć nadzorowana uczyła się na {it(gc["seen_sup"])} ({pc(gc["seen_sup"] / gc["reachable"])}), a sieć RL w 1,5 mln partii samouczenia odwiedziła {it(gc["seen_rl"])} ({pc(gc["seen_rl"] / gc["reachable"])}).

Pozycje dzielimy według tego, co może w nich zepsuć strona na ruchu. **Decyzyjna** to pozycja wygrana, w której co najmniej jeden ruch traci wygraną ({it(gc["decision"])} pozycji). **Krytyczna** to decyzyjna z dokładnie jednym ruchem wygrywającym ({it(gc["critical"])}); tu sieć musi trafić jedyny ruch. Pozostałe to pozycje **pewne** (każdy ruch wygrywa, {it(gc["types"]["pewna"])}), **przegrane** ({it(gc["types"]["przegrana"])}) i końcowe ({it(gc["terminal"])}). Finalna sieć RL bez przeszukiwania gra poprawnie w {pc(gc["rl_decision_ok"] / gc["decision"])} pozycji decyzyjnych i w {pc(gc["rl_critical_ok"] / gc["critical"])} krytycznych.

{fig("graf_policzalnosc.png")}

Przegląd (rysunek {figs["graf_przeglad.png"][0]}) skleja pozycje warstwy w {gr["overview_nodes"]} kubełków według wyniku przy idealnej grze, a przejścia w {gr["overview_edges"]} wstęgi. Pas wygranych owiec jest wąski: większość pozycji powstaje po błędach owiec. Najdłuższa idealna partia ({gr["longest_ideal_plies"]} półruchy) kończy się zamknięciem wilka przy $P = {gr["longest_ideal_plies"] // 2}$.

{fig("graf_przeglad.png")}

Do wygranej owcom wystarcza jednak mały fragment grafu. Jeśli owce grają jeden ustalony ruch optymalny, a wilk wszystkimi ruchami, ze startu domyślnego powstaje graf {it(gd["ideal_nodes"])} pozycji i {it(gd["ideal_edges"])} przejść, a z ośmiu startów {it(g8["ideal_nodes"])} pozycji (rysunek {figs["graf_strategia.png"][0]}). Każda jego ścieżka kończy się wygraną owiec; jest w nim {it(gc["ideal_sub_decision"])} pozycji decyzyjnych, w tym {it(gc["ideal_sub_critical"])} krytycznych. Wszystkie trzy poziomy grafu można oglądać w aplikacji prezentacyjnej (widok „Graf gry”, `scripts/export_graph.py`).

{fig("graf_strategia.png")}

## 6. Uczenie nadzorowane

**Dane i kodowanie.** Zbiór to {it(wo["reachable_nonterminal"])} osiągalnych stanów nieterminalnych, podzielonych losowo 80/10/10 na trening ({it(n_train)}), walidację i test. Sieć dostaje 65 wejść: 32 bity owiec, 32 bity wilka (one-hot) i bit strony na ruchu. Architektura: 65, 128 (ReLU), 64 (ReLU), 1 (tanh), {it(bn["n_params"])} parametrów, MSE, Adam, 150 000 kroków (paczki po 256) z early stopping na walidacji.

**Cele.** A: sam wynik, $t = v$. B: wynik i odległość do końca, $t = v(1 - 0{{,}}5\\, d / 44)$, dzięki czemu zwycięzca woli szybszą wygraną, a przegrany dłuższą obronę.

**Miary.** Ogólna dokładność jest myląca, bo sieć mówiąca zawsze „wygrywa wilk” miałaby jej ponad 90%. Mierzymy więc osobno dla stron i zwycięzców, a jako miarę główną **utrzymanie wygranej**: w pozycjach wygranych dla strony na ruchu odsetek, w których ruch sieci zachowuje wygraną.

**Wagi przykładów.** Porównaliśmy trzy tryby: bez wag, wagi wyrównujące klasy „wygrywa wilk” i „wygrywają owce”, oraz wagi pozycji decyzyjnych (`path`), opisane niżej.

{table(["wariant", "znak: wygr. wilk", "znak: wygr. owce", "znak zbalans.", "utrzym. wilk", "utrzym. owce", "owce, pozycje decyzyjne"], var_rows)}

Cel A bez wag rozpoznaje wygraną owiec tylko w {pc(an["test"]["sign_acc_winner_sheep"])} pozycji i utrzymuje ją w {pc(an["test"]["keep_win_sheep"])}: sieć nauczyła się głównie, że zwykle wygrywa wilk. Na miarach pozycyjnych cel B jest lepszy od A w każdym trybie wag; w partiach (tabela niżej) nie zawsze.

**Znalezisko: rozkład danych to nie rozkład pozycji w grze.** Model B bez wag utrzymywał wygraną owiec w {pc(bn["test"]["keep_win_sheep"], 2)} pozycji testowych, a mimo to przeciw idealnemu losowemu wilkowi wygrał tylko {bn_rnd["sheep_wins"]} z {bn_rnd["games"]} partii. Rozbiór partii (gra kończona na pierwszym błędzie owiec) pokazał, że z {err["B_none"]["games"]} partii {err["B_none"]["lost"]} przegranych pochodziło z zaledwie {err["B_none"]["positions"]} pozycji, a {err["B_none"]["top_games"]} z jednej (owce wygrywają w niej w {err["B_none"]["top_depth"]} półruchach). Idealny wilk, broniąc się najdłużej, prowadzi grę właśnie do takich pozycji, a losowa próbka stanów prawie ich nie zawiera.

Dlatego dodaliśmy wagi `path`: przechodzimy grę od wszystkich startów, owce wykonują tylko ruchy zachowujące wygraną, wilk wszystkie; pozycje owiec na tej ścieżce i ich dzieci (między nimi sieć wybiera ruch) dostają wagę 10. Takich pozycji jest {it(sup["decision"]["states"])}, w treningu {it(sup["decision"]["in_train"])}. Model B_path wygrał {bp_rnd["sheep_wins"]} z {bp_rnd["games"]} partii.

{table(["wariant", "owce vs deterministyczny wilk", "owce vs idealny losowy wilk"], match_rows)}

{fig("nadz_trening.png")}

**Uogólnianie.** Przy tym samym budżecie kroków i early stopping trenowaliśmy na coraz większej części stanów:

{table(["część stanów", "stany", "utrzym. owce (test)", "owce vs idealny wilk"], gen_rows)}

Miara pozycyjna rośnie płynnie, a wynik partii skokowo, bo partia wymaga kilkudziesięciu poprawnych decyzji z rzędu. Podobnie jak w kółku i krzyżyku sieć uczy się w dużej mierze konkretnych pozycji. Rozmiar sieci przy 80% danych:

{table(["warstwy ukryte", "parametry", "utrzym. owce", "owce vs idealny wilk"], size_rows)}

{fig("nadz_uogolnianie.png")}

{fig("nadz_bledy.png")}

## 7. Sieć z przeszukiwaniem

**Dostrojenie.** Sprawdziliśmy wagę ×30 i dotrenowanie B_path z krokiem $10^{{-4}}$. Zgodnie z regułą ustaloną z góry model wybieraliśmy na walidacji (utrzymanie wygranej owiec):

{table(["wariant", "walidacja: owce", "test: owce", "owce vs det.", "owce vs idealny"], tune_rows)}

Reguła wskazała {sup_final}, który ma najlepsze miary pozycyjne, ale gra gorzej niż pozostałe warianty. To drugi raz, gdy miara pozycyjna wskazała gorszego gracza.

**Przeszukiwanie.** Zamiast jednego kroku sprawdzamy wszystkie warianty na $d$ półruchów (negamax) i dopiero liście oceniamy siecią; stany końcowe oceniamy regułami, z premią za bliskość wygranej. Drzewo budujemy wektorowo poziomami, a wszystkie liście oceniamy jedną paczką sieci.

{table(["model", "d", "utrzym. owce (test)", "owce vs det.", "owce vs idealny", "czas ruchu [ms]"], search_rows)}

Przeszukiwanie kompensuje słabszą sieć: B_none przechodzi od {srch_none[1]["sheep_vs_ideal"]} do {srch_none[3]["sheep_vs_ideal"]} wygranych na {srch_none[3]["games"]} przy $d = 3$. Model {sup_final} przy $d = 3$ wygrał {srch_fin[3]["sheep_vs_ideal"]} z {srch_fin[3]["games"]} partii przy czasie ruchu {fl(srch_fin[3]["ms_per_move"])} ms. Zależność od $d$ nie jest monotoniczna ($d = 2$: {srch_fin[2]["sheep_vs_ideal"]}), co wyjaśnia parzystość liści: przy nieparzystym $d$ liście drzewa (dla korzenia z owcami na ruchu) mają wilka na ruchu, przy parzystym owce. Sprawdziliśmy to bezpośrednio (`scripts/parity.py`) na {it(pg["roots"])} pozycjach owiec z partii: sieć ocenia liście z owcami na ruchu wyraźnie gorzej (dokładność znaku {pc(pg["all_nodes_sign_acc_owce"], 2)} wobec {pc(pg["all_nodes_sign_acc_wilk"], 2)} dla liści z wilkiem na ruchu), a utrzymanie wygranej owiec na tych pozycjach układa się według parzystości: {", ".join(f"$d = {d}$: {pc(v, 2)}" for d, v in pkw.items())}. Hipoteza parzystości się potwierdza; to korelacja, a nie dowód przyczynowy, ale spójna z wynikami partii. Błędy przy większym $d$ dotyczą pozycji ze środka gry, w których skutki złego ruchu leżą kilkanaście półruchów za horyzontem.

Weryfikacja na większej liczbie partii (95% przedziały Wilsona (1927) dla odsetka przegranych):

{table(["model", "d", "przegrane owiec", "przedział 95%"], ver_rows)}

**Idealny wilk nie jest górną granicą przeciw omylnym owcom.** Owce, które z prawdopodobieństwem 0,05 robią losowy ruch, przegrywają z idealnym losowym wilkiem w {pc(ideal05["wolf_wins"] / ideal05["games"])} partii, a z niektórymi sieciami częściej, np. z B_none przy $d = 3$ w {pc(bn_d3["wolf_vs_eps_0.05"] / bn_d3["n_wolf"])} (tabela w rozdziale 9). Idealny gracz w przegranej pozycji wybiera najdłuższą obronę, co jest optymalne przeciw bezbłędnemu przeciwnikowi, ale nie przeciw takiemu, który się myli.

{fig("przeszukiwanie.png")}

## 8. Uczenie ze wzmocnieniem: self-play i TD(λ)

**Zasada.** W tym etapie solver służy wyłącznie jako sędzia przy ocenie. Nie wybiera ruchów, nie daje celów ani wag; kod treningu go nie importuje. Sieć (ta sama architektura i kodowanie, inicjalizacja losowa) gra sama ze sobą obiema stronami i uczy się tylko z wyników tych partii.

**Trening.** Partie toczą się po 256 naraz, wektorowo. Eksploracja ε-zachłanna (ε od 0,2 do 0,02 liniowo), losowa kolumna wilka i strona zaczynająca, $\\gamma = 0{{,}}98$. Pary (stan, λ-zwrot) trafiają do bufora powtórek z 200 tys. ostatnich stanów, po każdej paczce partii 64 kroki Adama. Porównaliśmy $\\lambda \\in \\{{0;\\ 0{{,}}7;\\ 1\\}}$ z ucinaniem po ruchach eksploracyjnych oraz $\\lambda = 0{{,}}7$ bez ucinania, każdy po {it(best_rl_run["final_curve_point"]["games"])} partii (ok. {best_rl_run["final_curve_point"]["train_seconds"] / 60:.0f} min na jednym rdzeniu).

{fig("rl_krzywe.png")}

Wszystkie przebiegi uczą się szybko: już po 100 do 200 tys. partii sieć bez przeszukiwania wygrywa owcami prawie wszystkie partie z idealnym wilkiem. Utrzymanie wygranej na losowych pozycjach testowych zatrzymuje się jednak na poziomie od 90 do 95%.

{table(["przebieg", "walidacja: owce", "test: owce", "test: wilk", "owce vs det.", "owce vs idealny", "pokrycie poz. decyzyjnych"], rl_rows)}

Reguła wyboru na walidacji wskazała {tags[best_rl]}, który w partiach jest najsłabszy. Weryfikacja na większej liczbie partii z idealnym losowym wilkiem:

{table(["przebieg", "przegrane owiec, d = 1", "przedział 95%", "owce vs idealny, d = 3"], rlv_rows)}

Sieć TD(0) z pierwszego przebiegu bez żadnego przeszukiwania nie przegrała żadnej z {it(rlv["lam0"]["games"])} partii z idealnym wilkiem. **Rozrzut między ziarnami jest jednak duży.** Dla λ = 0 i λ = 0,7 dołożyliśmy po dwa przebiegi z innymi ziarnami (`scripts/seeds_td.py`, przegrane owiec na {it(seeds["games"])} partiach z nowym ziarnem):

{table(["λ", "ziarno", "test: owce", "przegrane, d = 1", "przegrane, d = 3"], seed_rows)}

Dla λ = 0 przegrane przy $d = 1$ wahają się od {s0["losses_d1"]["min"]:.0f} do {s0["losses_d1"]["max"]:.0f}, a przy $d = 3$ od {s0["losses_d3"]["min"]:.0f} do {s0["losses_d3"]["max"]:.0f}: wynik pierwszego przebiegu był szczęściem jednego ziarna. Dla λ = 0,7 jest od {s7["losses_d1"]["min"]:.0f} do {s7["losses_d1"]["max"]:.0f} przy $d = 1$ i od {s7["losses_d3"]["min"]:.0f} do {s7["losses_d3"]["max"]:.0f} przy $d = 3$. **λ = 0,7 jest więc wyraźnie stabilniejsze niż λ = 0**, a połączenie λ = 0,7 z przeszukiwaniem na 3 półruchy okazało się najbardziej odporne na los. Cel Monte Carlo ($\\lambda = 1$) ma największą wariancję (każdy błąd sieci zmienia cel wszystkich wcześniejszych pozycji partii) i gra najgorzej, choć ma najlepsze miary pozycyjne i najwyższe pokrycie pozycji decyzyjnych. Wariant bez ucinania ma najgorsze miary owiec, ale jako wilk najlepiej wykorzystuje błędy omylnych owiec (wygrywa z owcami z ε = 0,05 w {pc(nocut["wolf_vs_eps_0.05"] / nocut["n_wolf"])} partii), bo uczył się wartości gry przeciw przeciwnikowi, który czasem gra losowo.

{fig("rl_partia.png")}

## 9. Porównanie i wybór finalnego gracza

{table(["gracz", "d", "test: owce", "test: wilk", "owce vs det.", "owce vs idealny", "wilk vs owce z ε = 0,05 / 0,1 / 0,3", "czas treningu"], cmp_rows)}

Uczenie nadzorowane wygrywa miary pozycyjne, bo zna wartość każdej pozycji, także tych po błędach owiec. Uczenie ze wzmocnieniem wygrywa partie, bo uczy się na pozycjach, które powstają w rozsądnej grze obu stron; w uczeniu nadzorowanym ten sam efekt trzeba było wymusić wagami `path`. Kosztem RL jest czas: ok. {best_rl_run["final_curve_point"]["train_seconds"] / 60:.0f} min i {it(best_rl_run["final_curve_point"]["states_seen"])} stanów z self-play wobec ok. 2 min i {it(n_train)} stanów z solvera, przy czym uczenie nadzorowane wymaga pełnego rozwiązania gry, a RL tylko reguł.

**Zmiana protokołu wyboru.** Trzy razy (rozdziały 6, 7 i 8) miara pozycyjna na walidacji wskazała gorszego gracza. Wcześniejsze wybory zostawiamy w tabelach bez zmian, ale dla gracza w widgecie przyjęliśmy nowy protokół: wybór na partiach z ziarnem A ({it(fin["table_a"][0]["games"])} partii owiec z idealnym losowym wilkiem dla każdego kandydata; przy remisie mniejsze $d$, potem wynik wilka przeciw owcom z ε = 0,05), a raport na świeżych partiach z ziarnem B.

Wybór (ziarno A):

{table(["kandydat", "d", "przegrane owiec", "wilk vs ε = 0,05"], a_rows)}

Raport (ziarno B):

{table(["rola", "gracz", "przegrane owiec", "przedział 95%", "owce vs det.", "wilk vs ε = 0,05 / 0,1 / 0,3"], b_rows)}

Finalnym graczem jest **{winner["name"]} z $d = {winner["depth"]}$**: sieć nauczona wyłącznie przez self-play, bez przeszukiwania.

**Po jakich rozwiązaniach porusza się finalna sieć.** Graf z rozdziału 5.1 pozwala sprawdzić strategię sieci w całości, a nie tylko na próbce partii. Gdy sieć gra za owce, a wilk wszystkimi legalnymi ruchami, ze startu domyślnego powstaje {it(gd["net_nodes"])} pozycji, zanim sieć straci wygraną (bez ucinania {it(gd["net_full_nodes"])}). Ze strategią idealną ma {it(gd["common_nodes"])} pozycji wspólnych. Z {it(gd["net_sheep_moves"])} ruchów sieci {it(gd["net_same_as_ideal"])} to ruch idealny, {it(gd["net_other_but_wins"])} to inny ruch, który nadal wygrywa (zwykle wolniej), a **{gd["net_loses_win"]} traci wygraną** (rysunek {figs["graf_strategia_sieci.png"][0]}). Z ośmiu startów takich ruchów jest {g8["net_loses_win"]}. Istnieje więc wilk, który ogrywa finalną sieć; w partiach z idealnym losowym wilkiem zdarza się to rzadko, bo musi on trafić właśnie w te kilka pozycji. Gdy sieć gra za wilka przeciw owcom grającym wszystkimi ruchami optymalnymi, graf ma {it(gw["nodes"])} pozycji zamiast {it(gw["all_wolf_nodes"])}, a sieć wybiera najdłuższą obronę w {pc(gw["wolf_longest_defence"] / gw["wolf_moves"])} decyzji.

{fig("graf_strategia_sieci.png")}

### 9.1. Uogólnianie poza rozkład treningowy

Wszystkie wcześniejsze partie zaczynały się od ośmiu standardowych startów, na których trenowała sieć RL. Żeby sprawdzić, czy sieć nauczyła się gry, a nie tylko zapamiętała pozycje, podzieliliśmy pozycje wygrane dla strony na ruchu na trzy grupy, osobno dla każdej sieci: A to pozycje widziane w treningu tej sieci, B to pozycje osiągalne ze startów, ale niewidziane w treningu, a C to pozycje nieosiągalne z żadnego standardowego startu ({it(gcnt["unreachable_legal"])} legalnych pozycji). Pozycji z grupy C nie widziała żadna sieć, bo i self-play, i zbiór z solvera obejmowały tylko pozycje osiągalne. Z każdej grupy losujemy do {it(gen["keep_win"][0]["n_sheep"] + gen["keep_win"][0]["n_wolf"])} pozycji i mierzymy utrzymanie wygranej (kolumna „krytyczne”: tylko pozycje owiec z dokładnie jednym ruchem wygrywającym).

{table(["sieć", "grupa", "d", "owce", "owce, krytyczne", "wilk"], ood_rows)}

Partie owiec przeciw idealnemu losowemu wilkowi, rozpoczęte od losowych pozycji wygranych dla owiec:

{table(["owce", "pozycje startowe", "przegrane owiec", "przedział 95%"], gen_game_rows)}

Dla porównania: ze standardowych startów finalna sieć RL przegrywa owcami 2 na 10 000 partii. Najbardziej obrazowy test to starty z owcami na swoim miejscu i wilkiem postawionym gdziekolwiek na wierszach 5 do 8. Każda taka pozycja jest wygrana dla owiec, ale większość z nich jest nieosiągalna ze standardowych startów. Z {len(cust)} niestandardowych startów sieć RL bez przeszukiwania przegrywa w {cust_bad}, łącznie {it(cust_rl)} z {it(cust_games)} partii; najgorszy jest start z wilkiem na {cust_worst["square"]}, gdy {"zaczyna wilk" if cust_worst["turn"] == "wilk" else "zaczynają owce"} ({cust_worst["rl_d1"]["losses"]} z {cust_worst["rl_d1"]["games"]} przegranych). Sieć nadzorowana z przeszukiwaniem na 3 półruchy przegrywa z tych samych startów {it(cust_sup)} {"partię" if cust_sup == 1 else "partie" if cust_sup % 10 in (2, 3, 4) and cust_sup % 100 not in (12, 13, 14) else "partii"}.

**Wniosek.** Sieć RL wyraźnie gubi się poza rozkładem, na którym trenowała: najbardziej w pozycjach krytycznych i w partiach od nowych startów. Sieć nadzorowana, uczona także na pozycjach po błędach (czyli na szerszym rozkładzie), uogólnia znacznie lepiej, a przeszukiwanie na 3 półruchy częściowo kompensuje błędy obu sieci. To druga strona wniosku z rozdziału 8: self-play skupia dane na pozycjach z rozsądnej gry, co daje świetną grę od standardowych startów, ale słabsze uogólnianie na pozycje, do których rozsądna gra nie prowadzi. W aplikacji prezentacyjnej te pozycje można ustawić w edytorze pozycji („Własna pozycja”).

## 10. Wnioski, ograniczenia i możliwe rozszerzenia

**Wnioski.**

1. Biblioteka napisana od zera w NumPy działa poprawnie (test gradientu, XOR, testy jednostkowe) i wystarcza do uczenia sieci z milionami przykładów.
2. Uczenie nadzorowane daje lepsze oceny losowych pozycji, uczenie ze wzmocnieniem lepszą grę. O jakości gracza decyduje rozkład danych: rzadkie pozycje na ścieżce poprawnej gry są ważniejsze niż średnia po wszystkich stanach.
3. Miary pozycyjne na walidacji nie przewidują wyniku partii; gracza trzeba wybierać na partiach.
4. Płytkie przeszukiwanie ($d = 3$) wyrównuje różnice między modelami: każdy testowany model wygrywa z nim owcami prawie wszystkie partie z idealnym wilkiem.
5. Idealny gracz nie jest najlepszym przeciwnikiem dla omylnego rywala; sieci lepiej wykorzystują błędy owiec.
6. Wyniki RL bez przeszukiwania mocno zależą od ziarna; λ = 0,7 jest stabilniejsze niż λ = 0. Jeden przebieg na konfigurację nie wystarcza do wniosków o różnicach rzędu pojedynczych partii na tysiące.
7. Sieć RL uogólnia słabiej niż nadzorowana: od nowych pozycji startowych, których nie było w treningu, przegrywa wielokrotnie częściej niż od standardowych startów.

**Ograniczenia.** Wyniki dotyczą jednej, małej gry z pełnym rozwiązaniem; wnioski o rozkładzie danych mogą zależeć od tego, jak bardzo asymetryczna jest gra. Większość konfiguracji ma jeden przebieg (dla RL λ = 0 i 0,7 po trzy ziarna, które pokazały duży rozrzut). Hiperparametry (krok uczenia, rozmiar bufora, mnożnik wag `path`) nie były strojone systematycznie. Część różnic w partiach (rzędu pojedynczych partii na tysiąc) mieści się w szumie, co pokazują przedziały ufności. Wybór finalnego gracza na partiach z idealnym wilkiem korzysta z solvera jako sędziego, czego w grze bez rozwiązania nie da się zrobić.

**Możliwe rozszerzenia.** RL zainicjalizowany siecią nadzorowaną (dostrojenie self-playem); gra n×n (np. kółko i krzyżyk na większej planszy) z warstwą konwolucyjną w bibliotece; głębsze przeszukiwanie z alfa-betą i sieć jako funkcja oceny; uczenie polityki zamiast funkcji wartości.

## Bibliografia

1. Samuel A. L. (1959). Some Studies in Machine Learning Using the Game of Checkers. *IBM Journal of Research and Development*, 3(3), 210–229.
2. Tesauro G. (1995). Temporal Difference Learning and TD-Gammon. *Communications of the ACM*, 38(3), 58–68.
3. Sutton R. S., Barto A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
4. Watkins C. J. C. H. (1989). *Learning from Delayed Rewards*. PhD thesis, University of Cambridge.
5. Kingma D. P., Ba J. (2015). Adam: A Method for Stochastic Optimization. *ICLR 2015*.
6. Glorot X., Bengio Y. (2010). Understanding the difficulty of training deep feedforward neural networks. *AISTATS 2010*.
7. He K., Zhang X., Ren S., Sun J. (2015). Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification. *ICCV 2015*.
8. Wilson E. B. (1927). Probable Inference, the Law of Succession, and Statistical Inference. *Journal of the American Statistical Association*, 22(158), 209–212.

## Dodatek: odtwarzanie wyników

Aplikacja prezentacyjna (`presentation/`, uruchamiana `scripts/present.sh`) pokazuje grę z siecią i animację przepływu aktywacji w three.js; sieć i reguły są tam przepisane do JavaScriptu, a zgodność z Pythonem sprawdza test na ok. 2000 pozycjach. Wszystkie wyniki odtwarza `scripts/reproduce.sh` (ok. 70 min na czterech rdzeniach, tryb `--quick` kilka minut), a ten szkic `scripts/make_report.py`. Szczegóły w `README.md`.
"""
    # nazwy modeli: polski przecinek dziesiętny i jednoznaczny opis dawnego modelu finalnego
    text = text.replace("λ=0.7", "λ = 0,7")
    text = re.sub(r"λ=(\d)", r"λ = \1", text)
    text = text.replace("(finalny)", "(wybrany na walidacji)")
    # zakresy stron w bibliografii zapisujemy bez półpauzy
    text = text.replace("210–229", "210 do 229").replace("58–68", "58 do 68").replace("209–212", "209 do 212")
    bad = re.findall(r".{0,30}[–—].{0,30}", text)
    if bad:
        raise SystemExit("w tekście są pauzy lub półpauzy:\n" + "\n".join(bad))
    DOCS.mkdir(exist_ok=True)
    (DOCS / "sprawozdanie.md").write_text(text, encoding="utf-8", newline="\n")
    words = len(re.findall(r"\w+", re.sub(r"\$[^$]*\$|!\[.*?\]\(.*?\)|\|", " ", text)))
    print(f"zapisano docs/sprawozdanie.md (ok. {words} słów, {len(FIGURES)} rysunków)")


if __name__ == "__main__":
    main()
