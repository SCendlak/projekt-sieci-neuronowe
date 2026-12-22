"""Sprawdzenie widoku „Graf gry” w Chromium i Firefoksie (Playwright, bez okna).

Dla każdej przeglądarki: partia AI kontra AI (żeby była „bieżąca partia”), otwarcie grafu,
poziom A z najechaniem na kubełek, poziom B z przybliżeniem, przesuwaniem (pomiar kl./s),
najechaniem i kliknięciem punktu oraz wszystkimi nakładkami, poziom C z przybliżeniem do
mini plansz, najechaniem i kliknięciem węzła (także z nakładką strategii sieci RL), wariant
sieci za wilka, poziom D (policzalność), powrót do gry. Kl./s mierzone przy przesuwaniu i
metodą ``bench`` (60 pełnych przerysowań w kolejnych klatkach). Zrzuty do
``presentation/screenshots/_all/graph_*.png`` (wybrane kopiowane wyżej, ``scripts/shots.py``),
wynik do ``presentation/screenshots/graph_check.json``.

    uv run --with playwright playwright install chromium firefox    # raz
    uv run --with playwright python scripts/graph_check.py
"""

from __future__ import annotations

import functools
import json
import re
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

from shots import RESULTS, SHOTS, keep, prepare

ROOT = Path(__file__).resolve().parents[1] / "presentation"


def serve() -> tuple[ThreadingHTTPServer, str]:
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(ROOT)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/"


def screen_of(page, expr: str) -> tuple[float, float]:
    """Współrzędne ekranowe punktu świata (wyrażenie JS z ``g`` = GraphView) względem strony."""
    x, y = page.evaluate(f"(() => {{ const g = window.__app.graph.view(); return {expr}; }})()")
    box = page.locator(".g-2d").bounding_box()
    return box["x"] + x, box["y"] + y


def run(browser_type, name: str, url: str) -> dict:
    out: dict = {"browser": name}
    browser = browser_type.launch(
        **({"args": ["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"]} if name == "chromium" else {})
    )
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(url + "?test")
    page.wait_for_selector("#loading.hidden", state="attached")
    # krótka partia AI kontra AI, żeby była „bieżąca partia”
    page.evaluate("window.__app.setSpeed(0)")
    page.evaluate("window.__app.startAI({wolf: 'rl', sheep: 'rl'})")
    page.wait_for_function("window.__app.phase() === 'end'", timeout=60_000)
    plies = page.evaluate("window.__app.app.plies")
    t0 = time.time()
    page.keyboard.press("g")
    page.wait_for_function("window.__app.graph.view().loaded", timeout=60_000)
    out["load_seconds"] = round(time.time() - t0, 2)
    page.wait_for_timeout(300)
    pre = f"graph_{name}_" if name != "chromium" else "graph_"

    # poziom A: przegląd, dowód skończoności, najechanie na kubełek
    x, y = screen_of(
        page,
        "(() => { const nd = [...g.sankey().nodes.values()].find((n) => n.li === 20 && n.c === 1);"
        " return g.toScreen(nd.li + 0.15, nd.y + nd.h / 2); })()",
    )
    page.mouse.move(x, y)
    page.wait_for_timeout(200)
    out["A_tooltip"] = page.locator(".g-tip").is_visible()
    page.screenshot(path=str(SHOTS / f"{pre}A_przeglad.png"))

    # poziom B: wszystkie punkty, animacja solvera, przesuwanie, najechanie, kliknięcie, nakładki
    page.keyboard.press("2")
    page.wait_for_timeout(400)
    page.screenshot(path=str(SHOTS / f"{pre}B_wszystkie.png"))
    out["B_bench_fps"] = round(page.evaluate("window.__app.graph.bench(60)"), 1)
    page.keyboard.press("s")
    page.wait_for_timeout(2500)
    out["B_solver_cut"] = page.evaluate("window.__app.graph.view().cut")
    out["B_solver_fps"] = round(page.evaluate("window.__app.graph.fps(1000)"), 1)
    page.screenshot(path=str(SHOTS / f"{pre}B_solver.png"))
    page.wait_for_function("!window.__app.graph.view().animating", timeout=15_000)
    cx, cy = 760, 560
    page.mouse.move(cx, cy)
    for _ in range(6):
        page.mouse.wheel(0, -300)
        page.wait_for_timeout(60)
    page.mouse.down()
    t0 = time.time()
    for k in range(90):
        page.mouse.move(cx + 3 * (k % 30) - 45, cy + (k % 7), steps=1)
        page.wait_for_timeout(8)
    page.mouse.up()
    out["B_pan_fps"] = round(page.evaluate("window.__app.graph.fps(1500)"), 1)
    out["B_pan_seconds"] = round(time.time() - t0, 2)
    page.keyboard.press("r")
    page.keyboard.press("+")
    page.keyboard.press("+")
    page.wait_for_timeout(200)
    # punkt widoczny na ekranie: pierwszy trafiony przez pointAt w okolicy środka wykresu
    mx, my = screen_of(
        page,
        "(() => { for (let dy = 0; dy < 300; dy += 3) for (let dx = 0; dx < 300; dx += 3) {"
        " const p = g.pointAt(600 + dx, 400 + dy); if (p !== null) return g.toScreen(g.pos[2 * p], g.pos[2 * p + 1]); }"
        " return [0, 0]; })()",
    )
    page.mouse.move(mx - 40, my - 40)
    page.mouse.move(mx, my)
    page.wait_for_timeout(250)
    out["B_tooltip"] = page.locator(".g-tip").is_visible()
    page.screenshot(path=str(SHOTS / f"{pre}B_najechanie.png"))
    page.mouse.click(mx, my)
    page.wait_for_timeout(250)
    info = page.inner_text(".g-info")
    out["B_click_info"] = info[:120].replace("\n", " | ")
    out["B_click_has_moves"] = "ruch idealny" in info and "ruch sieci RL" in info and "pozycja" in info
    page.screenshot(path=str(SHOTS / f"{pre}B_klikniecie.png"))
    page.keyboard.press("r")
    for cb in ("ideal", "decision", "critical", "errors", "game"):
        page.check(f'[data-ov="{cb}"]')
    page.wait_for_timeout(300)
    page.screenshot(path=str(SHOTS / f"{pre}B_nakladki.png"))
    out["B_overlays_bench_fps"] = round(page.evaluate("window.__app.graph.bench(60)"), 1)
    for cb in ("ideal", "decision", "critical", "errors", "game"):
        page.uncheck(f'[data-ov="{cb}"]')
    page.select_option(".g-bg", "seenRL")
    page.wait_for_timeout(300)
    page.screenshot(path=str(SHOTS / f"{pre}B_widziane_RL.png"))
    out["B_live_counter"] = page.inner_text(".g-live").replace("\n", " | ")
    page.select_option(".g-bg", "all")

    # poziom C: strategia idealna, nakładka strategii sieci, sieć za wilka
    page.keyboard.press("3")
    page.wait_for_timeout(400)
    page.screenshot(path=str(SHOTS / f"{pre}C_strategia.png"))
    page.check("[data-net]")
    page.wait_for_timeout(400)
    page.screenshot(path=str(SHOTS / f"{pre}C_siec.png"))
    # węzeł, w którym sieć traci wygraną (źródło czerwonej krawędzi)
    node = "(() => { const sg = g.meta.strategy[g.variant]; return sg.edges.find((e) => e[2] & 8)[0]; })()"
    k = page.evaluate(f"(() => {{ const g = window.__app.graph.view(); return {node}; }})()")
    where = f"(() => {{ const sg = g.meta.strategy[g.variant]; return g.toScreen(sg.layer[{k}], sg.y[{k}]); }})()"
    nx, ny = screen_of(page, where)
    page.mouse.move(nx, ny)
    for _ in range(9):
        page.mouse.wheel(0, -300)
        page.wait_for_timeout(50)
    nx, ny = screen_of(page, where)
    page.mouse.move(nx - 60, ny - 60)
    page.mouse.move(nx, ny)
    page.wait_for_timeout(250)
    out["C_tooltip"] = page.locator(".g-tip").is_visible()
    page.mouse.click(nx, ny)
    page.wait_for_timeout(250)
    info = page.inner_text(".g-info")
    out["C_click_info"] = info[:120].replace("\n", " | ")
    out["C_click_net_loses"] = "traci tu wygraną" in info
    page.mouse.move(nx + 200, ny + 150)
    page.wait_for_timeout(100)
    page.screenshot(path=str(SHOTS / f"{pre}C_przyblizenie.png"))
    page.select_option(".g-variant", "all")
    page.wait_for_timeout(300)
    out["C_all_bench_fps"] = round(page.evaluate("window.__app.graph.bench(30)"), 1)
    page.screenshot(path=str(SHOTS / f"{pre}C_siec_8_startow.png"))
    page.select_option(".g-variant", "wolfnet")
    page.wait_for_timeout(400)
    page.screenshot(path=str(SHOTS / f"{pre}C_siec_wilk.png"))
    page.select_option(".g-variant", "default")

    # poziom D: policzalność
    page.keyboard.press("4")
    page.wait_for_timeout(300)
    funnel = re.sub(r"\s", " ", page.inner_text(".g-funnel"))
    out["D_funnel_numbers"] = all(t in funnel for t in ("76 245 120", "2 301 440", "2 013 760", "1 788 326", "660 325"))
    page.screenshot(path=str(SHOTS / f"{pre}D_policzalnosc.png"))

    # powrót do gry bez utraty stanu partii
    page.keyboard.press("g")
    page.wait_for_timeout(200)
    out["back_to_game_plies_kept"] = page.evaluate("window.__app.app.plies") == plies and not page.evaluate(
        "window.__app.graph.view().active"
    )
    out["page_errors"] = errors
    browser.close()
    return out


def main() -> None:
    prepare()
    srv, url = serve()
    results = []
    with sync_playwright() as p:
        for bt, name in ((p.chromium, "chromium"), (p.firefox, "firefox")):
            r = run(bt, name, url)
            results.append(r)
            print(json.dumps(r, ensure_ascii=False))
    srv.shutdown()
    keep()
    (RESULTS / "graph_check.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
