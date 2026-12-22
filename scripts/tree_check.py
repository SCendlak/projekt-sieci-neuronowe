"""Sprawdzenie widoku „Drzewo ruchów” i nowego menu w Chromium i Firefoksie (Playwright, bez okna).

Dla każdej przeglądarki: partia AI kontra AI (ścieżka partii w drzewie), menu ⚙ i nakładka
skrótów (?), otwarcie drzewa (T) z pomiarem pobranych danych i pamięci strony, przejście
klawiaturą 8 poziomów w głąb i z powrotem, przejście myszą (dzieci, wnuk, ścieżka), trzy
filtry z porównaniem liczby partii ze startu z wartościami z Pythona (``tree_meta.json``),
„Gdzie sieć się myli?”, „Zagraj od tej pozycji”, kl./s w czasie przejść, błędy strony.
Zrzuty do ``presentation/screenshots/_all/`` (wybrane kopiowane wyżej, ``scripts/shots.py``),
wynik do ``presentation/screenshots/tree_check.json``.

    uv run --with playwright python scripts/tree_check.py
"""

from __future__ import annotations

import json
import time

from playwright.sync_api import sync_playwright

from graph_check import serve
from shots import RESULTS, SHOTS, keep, prepare

TREE = "window.__app.tree.view()"


def path_len(page) -> int:
    return page.evaluate(f"{TREE}.path.length")


def wait_status(page, text: str, timeout: float = 60) -> float:
    t0 = time.time()
    cond = f"document.querySelector('.t-status').textContent.includes({json.dumps(text)})"
    page.wait_for_function(cond, timeout=timeout * 1000)
    return round(time.time() - t0, 2)


def heap(page) -> float | None:
    """Zajęta pamięć JS strony w MB (tylko Chromium; wcześniej odśmiecanie, jeśli dostępne)."""
    mb = page.evaluate(
        "(() => { if (window.gc) window.gc();"
        " return performance.memory ? performance.memory.usedJSHeapSize : null; })()"
    )
    return round(mb / 2**20, 1) if mb else None


def focus_games(page) -> dict:
    return page.evaluate(f"(() => {{ const t = {TREE}; return t.games(t.focusIdx()); }})()")


def run(browser_type, name: str, url: str, meta: dict) -> dict:
    out: dict = {"browser": name}
    args = {
        "args": [
            "--use-angle=metal",
            "--enable-gpu",
            "--ignore-gpu-blocklist",
            "--enable-precise-memory-info",
            "--js-flags=--expose-gc",
        ]
    }
    browser = browser_type.launch(**(args if name == "chromium" else {}))
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pre = "" if name == "chromium" else f"{name}_"
    shot = lambda n: page.screenshot(path=str(SHOTS / f"{pre}{n}.png"))  # noqa: E731
    page.goto(url + "?test")
    page.wait_for_selector("#loading.hidden", state="attached")

    # partia AI kontra AI ze startu domyślnego: ścieżka partii w drzewie
    page.evaluate("window.__app.setSpeed(0)")
    page.evaluate("window.__app.startAI({wolf: 'rl', sheep: 'rl'})")
    page.wait_for_function("window.__app.phase() === 'end'", timeout=60_000)
    page.click("#again")
    page.wait_for_function("window.__app.phase() === 'end'", timeout=60_000)
    page.evaluate("document.getElementById('end').classList.add('hidden')")
    plies = page.evaluate("window.__app.app.plies")

    # menu ⚙ i nakładka skrótów
    page.click("#btn-menu")
    page.wait_for_timeout(150)
    out["menu_visible"] = page.locator("#menu").is_visible()
    shot("menu")
    page.keyboard.press("Escape")
    out["menu_closed_by_esc"] = not page.locator("#menu").is_visible()
    page.keyboard.press("Shift+Slash")
    page.wait_for_timeout(150)
    out["help_visible"] = page.locator("#help").is_visible()
    shot("pomoc")
    page.keyboard.press("Escape")
    out["help_closed"] = not page.locator("#help").is_visible()

    # drzewo: dane i pamięć
    mem0 = page.evaluate("performance.memory ? performance.memory.usedJSHeapSize : null")
    t0 = time.time()
    page.keyboard.press("t")
    page.wait_for_function(f"{TREE}.loaded", timeout=60_000)
    out["load_seconds"] = round(time.time() - t0, 2)
    page.wait_for_timeout(400)
    res = page.evaluate(
        "performance.getEntriesByType('resource')"
        ".map((e) => [e.name.split('/').pop(), e.transferSize || e.encodedBodySize])"
    )
    out["downloaded"] = {n: s for n, s in res if n.endswith((".bin", ".json"))}
    out["graph_data_loaded"] = any(n.startswith("graph_") for n, _ in res)
    out["heap_mb_before"] = round(mem0 / 2**20, 1) if mem0 else None
    mem1 = page.evaluate("performance.memory ? performance.memory.usedJSHeapSize : null")
    out["heap_mb_tree"] = round(mem1 / 2**20, 1) if mem1 else None
    out["tab_active"] = page.evaluate("document.getElementById('btn-tree').classList.contains('on')")
    out["game_path_len"] = path_len(page)
    out["game_path_matches_plies"] = out["game_path_len"] == plies + 1
    page.keyboard.press("Home")
    page.wait_for_timeout(300)
    out["root_is_default_start"] = page.evaluate(f"{TREE}.focusIdx()") == meta["default_start"]
    page.keyboard.press("ArrowRight")  # pierwszy ruch owiec: 7 dzieci, czytelny zrzut
    page.wait_for_timeout(400)
    shot("tree_start")
    page.keyboard.press("Home")
    page.wait_for_timeout(200)

    # klawiatura: 8 poziomów w głąb (z wyborem rodzeństwa) i z powrotem
    t0 = time.time()
    for k in range(8):
        if k % 3 == 1:
            page.keyboard.press("ArrowDown")
        page.keyboard.press("ArrowRight")
        page.wait_for_timeout(120)
    out["keyboard_depth"] = path_len(page) - 1
    for _ in range(8):
        page.keyboard.press("ArrowLeft")
        page.wait_for_timeout(120)
    out["keyboard_back_to_root"] = path_len(page) == 1
    out["nav_fps"] = round(page.evaluate(f"{TREE}.fps(({time.time() - t0} - 0.1) * 1000)"), 1)
    # mysz: 6 razy dziecko, raz wnuk, potem powrót przez ścieżkę
    for k in range(6):
        page.locator(".t-kid").nth(k % 2).click()
        page.wait_for_timeout(150)
    page.locator(".t-grand").first.click()
    page.wait_for_timeout(200)
    out["mouse_depth"] = path_len(page) - 1
    shot("tree_glebiej")
    page.locator(".t-crumb").first.click()
    page.wait_for_timeout(200)
    out["mouse_back_to_root"] = path_len(page) == 1

    # filtry: liczby partii ze startu domyślnego kontra Python
    fd = meta["filters_default"]
    checks = {}
    g = focus_games(page)
    checks["all"] = g["total"] / fd["all"]["games"]
    timings = {}
    for side, sname in ((1, "owce"), (0, "wilk")):
        page.click(f'[data-side="{side}"]')
        for mode in ("net", "ideal"):
            page.click(f'[data-mode="{mode}"]')
            timings[f"{mode}_{sname}"] = wait_status(page, "Z fokusu zostaje")
            g = focus_games(page)
            checks[f"{mode}_{sname}"] = g["total"] / fd[f"{mode}_{sname}"]["games"]
            if mode == "net" and sname == "owce":
                page.wait_for_timeout(300)
                shot("tree_siec")
    out["filter_ratio_js_to_python"] = {k: round(v, 6) for k, v in checks.items()}
    out["filters_match_python"] = all(abs(v - 1) < 1e-3 for v in checks.values())
    out["filter_seconds"] = timings
    out["heap_mb_after_filters"] = heap(page)

    # gdzie sieć się myli (owce, strategia sieci)
    page.click('[data-side="1"]')
    page.click('[data-mode="net"]')
    wait_status(page, "Z fokusu zostaje")
    t0 = time.time()
    page.click(".t-err")
    wait_status(page, "Najbliższy błąd", timeout=60)
    page.wait_for_timeout(300)
    out["error_search_seconds"] = round(time.time() - t0, 2)
    out["error_depth"] = path_len(page) - 1
    out["error_rl_child_loses"] = page.evaluate(f"{TREE}.kids.some((c) => c.rl && c.lose)")
    out["error_has_winning_alternative"] = page.evaluate(f"{TREE}.kids.some((c) => c.opt && !c.lose)")
    page.wait_for_timeout(400)
    shot("tree_blad")
    page.click('[data-mode="all"]')

    # zagraj od tej pozycji: dwa ruchy od korzenia, gra wilkiem
    page.keyboard.press("Home")
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(200)
    focus = page.evaluate(f"{TREE}.focusIdx()")
    page.click(".t-play")
    page.click('[data-play="0"]')
    page.wait_for_timeout(300)
    out["play_from_tree_closed"] = not page.evaluate(f"{TREE}.active")
    first = (
        "(() => { const a = window.__app.app;"
        " return window.__app.index(a.history.length ? a.history[0].state : a.state); })()"
    )
    out["play_from_focus"] = page.evaluate(first) == focus
    out["human_plays_wolf"] = page.evaluate("window.__app.app.players[0]") == "human"
    # dla porównania: pamięć z otwartym grafem gry i po jego zamknięciu (dane grafu są zwalniane)
    out["heap_mb_game"] = heap(page)
    page.keyboard.press("g")
    page.wait_for_function("window.__app.graph.view().loaded", timeout=60_000)
    page.wait_for_timeout(300)
    out["heap_mb_graph_open"] = heap(page)
    page.keyboard.press("g")
    page.wait_for_timeout(300)
    out["heap_mb_graph_closed"] = heap(page)
    shot("gra_od_pozycji")
    out["page_errors"] = errors
    browser.close()
    return out


def main() -> None:
    prepare()
    srv, url = serve()
    meta = json.loads((RESULTS.parent / "data" / "tree_meta.json").read_text())
    results = []
    with sync_playwright() as p:
        for bt, name in ((p.chromium, "chromium"), (p.firefox, "firefox")):
            r = run(bt, name, url, meta)
            results.append(r)
            print(json.dumps(r, ensure_ascii=False))
    srv.shutdown()
    keep()
    (RESULTS / "tree_check.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
