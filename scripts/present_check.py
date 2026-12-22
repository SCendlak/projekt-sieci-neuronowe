"""Sprawdzenie aplikacji prezentacyjnej w przeglądarce bez okna (Playwright, Chromium).

1. ``?selftest``: zgodność JS z Pythonem w przeglądarce.
2. Partia za wilka (przeciw sieci RL) i za owce (przeciw sieci nadzorowanej z przeszukiwaniem),
   rozgrywane kliknięciami w pola planszy.
3. AI kontra AI: pełna partia RL kontra RL z animacją i demo w pętli (co najmniej 2 partie).
4. Przewodnik „Jak sieć podjęła decyzję” w przód i w tył dla sieci RL i nadzorowanej,
   zrzut każdego kroku (``tour_rl_XX.png``, ``tour_sup_XX.png``) i przewodnik otwarty przed ruchem AI.
5. Zrzuty ekranu do ``presentation/screenshots/_all/`` (najważniejsze kopiowane do
   ``presentation/screenshots/``, patrz ``scripts/shots.py``) i pomiar klatek na sekundę.

Wynik: ``presentation/screenshots/check.json``. Wymaga Playwright::

    uv run --with playwright playwright install chromium     # raz
    uv run --with playwright python scripts/present_check.py
"""

from __future__ import annotations

import functools
import json
import random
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

    handler = functools.partial(Quiet, directory=str(ROOT))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/"


def wait_phase(page, phases: tuple[str, ...], timeout: float = 120) -> str:
    t0 = time.time()
    while time.time() - t0 < timeout:
        ph = page.evaluate("window.__app.phase()")
        if ph in phases:
            return ph
        page.wait_for_timeout(50)
    raise TimeoutError(f"faza {phases} nie nastąpiła")


def human_move(page, side: str, rng: random.Random) -> None:
    moves = page.evaluate("window.__app.legal()")
    if side == "wolf":  # wilk idzie w dół, kiedy może
        rows = [m[1] // 4 for m in moves]
        best = min(rows)
        moves = [m for m, r in zip(moves, rows, strict=True) if r == best]
    src, dst = rng.choice(moves)
    page.click(f'.cell[data-sq="{src}"]')
    page.click(f'.cell[data-sq="{dst}"]')


def play(page, side: str, opponent: str, shots: dict, out: dict, rng: random.Random) -> None:
    page.evaluate("document.getElementById('more-opts').open = true")  # ustawienia są pod „Więcej opcji”
    page.select_option("#opt-opponent", opponent)
    page.click("#play-wolf" if side == "wolf" else "#play-sheep")
    first_ai = True
    while True:
        ph = wait_phase(page, ("human", "ai", "end"))
        if ph == "end":
            break
        if ph == "ai":
            if first_ai and "animation" in shots:
                page.wait_for_timeout(1500)
                out["fps_animation"] = page.evaluate("window.__app.fps(1200)")
                out["anim_bar_visible_during_ai"] = page.locator("#anim-bar").is_visible()
                page.screenshot(path=str(SHOTS / shots.pop("animation")))
                if "architecture" in shots:
                    page.keyboard.press("Shift+A")
                    page.wait_for_timeout(400)
                    page.screenshot(path=str(SHOTS / shots.pop("architecture")))
                    page.keyboard.press("Shift+A")
                wait_phase(page, ("human", "end"))
                page.evaluate("window.__app.setSpeed(0)")
            first_ai = False
            wait_phase(page, ("human", "end"))
            continue
        if "ideal" in shots and out.get(f"{side}_plies", 0) >= 6:
            page.keyboard.press("i")
            page.wait_for_timeout(200)
            page.screenshot(path=str(SHOTS / shots.pop("ideal")))
            page.keyboard.press("i")
        human_move(page, side, rng)
        out[f"{side}_plies"] = out.get(f"{side}_plies", 0) + 2
    page.wait_for_selector("#end:not(.hidden)", state="attached")
    out[f"{side}_result"] = page.inner_text("#end-title")
    out[f"{side}_summary"] = page.inner_text("#end-sub")
    page.screenshot(path=str(SHOTS / shots.pop("end")))


def tour(page, prefix: str, out: dict, all_shots: bool) -> None:
    """Przewodnik w przód (zrzut każdego kroku) i w tył, potem zamknięcie."""
    page.keyboard.press("a")
    page.wait_for_selector("#tour:not(.hidden)", state="attached")
    n = page.evaluate("window.__app.tour.count()")
    fps = []
    for k in range(n):
        page.wait_for_timeout(450)
        assert page.evaluate("window.__app.tour.step()") == k
        if all_shots or k in (0, 2, 5, 6, n - 2):
            page.screenshot(path=str(SHOTS / f"tour_{prefix}_{k + 1:02d}.png"))
        fps.append(page.evaluate("window.__app.fps(400)"))
        if k < n - 1:
            page.keyboard.press("Space" if k % 2 else "ArrowRight")
    for _ in range(n - 1, 0, -1):
        page.keyboard.press("ArrowLeft")
        page.wait_for_timeout(120)
    assert page.evaluate("window.__app.tour.step()") == 0
    page.keyboard.press("Escape")
    page.wait_for_timeout(200)
    assert not page.evaluate("window.__app.tour.active()")
    out[f"tour_{prefix}"] = {"steps": n, "fps_min": min(fps), "fps_mean": sum(fps) / len(fps)}


def main() -> None:
    prepare()
    srv, url = serve()
    out: dict = {}
    rng = random.Random(0)
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

        page.goto(url + "?selftest")
        page.wait_for_function("document.title.startsWith('SELFTEST')", timeout=120_000)
        out["selftest"] = page.evaluate("window.__selftest")
        page.screenshot(path=str(SHOTS / "00_selftest.png"))

        page.goto(url + "?test")
        page.wait_for_selector("#loading.hidden", state="attached")
        out["webgl_renderer"] = page.evaluate(
            "(() => { const g = document.createElement('canvas').getContext('webgl2');"
            " const e = g && g.getExtension('WEBGL_debug_renderer_info');"
            " return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : null; })()"
        )
        page.screenshot(path=str(SHOTS / "01_start.png"))
        t0 = time.time()
        play(
            page,
            "wolf",
            "rl",
            {"animation": "02_animacja.png", "architecture": "03_architektura.png", "end": "04_koniec_wilk.png"},
            out,
            rng,
        )
        out["wolf_seconds"] = time.time() - t0
        out["fps_animation_rl"] = out.pop("fps_animation", None)
        page.click("#again")
        page.evaluate("window.__app.setSpeed(2)")
        t0 = time.time()
        play(
            page,
            "sheep",
            "sup",
            {
                "animation": "05_animacja_przeszukiwanie.png",
                "ideal": "06_ocena_idealna.png",
                "end": "07_koniec_owce.png",
            },
            out,
            rng,
        )
        out["sheep_seconds"] = time.time() - t0
        out["fps_animation_search"] = out.pop("fps_animation", None)

        # przewodnik przed jakimkolwiek ruchem AI (z ekranu startowego)
        page.goto(url + "?test")
        page.wait_for_selector("#loading.hidden", state="attached")
        page.keyboard.press("a")
        page.wait_for_selector("#tour:not(.hidden)", state="attached")
        page.wait_for_timeout(400)
        page.screenshot(path=str(SHOTS / "tour_start_01.png"))
        page.keyboard.press("Escape")
        page.wait_for_selector("#start:not(.hidden)", state="attached")

        # przewodnik dla sieci RL (owce, ruszają pierwsze) i dla sieci nadzorowanej (wilk)
        for prefix, side, opp, all_shots in (("rl", "wolf", "rl", True), ("sup", "sheep", "sup", False)):
            page.evaluate("window.__app.setSpeed(0)")
            page.evaluate(
                f"window.__app.start({0 if side == 'wolf' else 1}, {{opponent: '{opp}', first: "
                f"'{'sheep' if side == 'wolf' else 'wolf'}', col: 5}})"
            )
            wait_phase(page, ("human",))
            if side == "sheep":  # jeden ruch człowieka i odpowiedź sieci, żeby decyzja była ze środka gry
                human_move(page, side, rng)
                wait_phase(page, ("human", "end"))
            tour(page, prefix, out, all_shots)

        # AI kontra AI: pełna partia RL kontra RL z animacją ("szybko")
        page.goto(url + "?test")
        page.wait_for_selector("#loading.hidden", state="attached")
        page.evaluate("window.__app.setSpeed(1)")
        t0 = time.time()
        page.click("#play-ai")
        page.wait_for_timeout(2500)
        out["fps_aivai"] = page.evaluate("window.__app.fps(1500)")
        page.screenshot(path=str(SHOTS / "08_ai_kontra_ai.png"))
        page.keyboard.press("a")  # przewodnik w trakcie autogry wstrzymuje partię
        page.wait_for_timeout(500)
        plies_before = page.evaluate("window.__app.app.plies")
        page.wait_for_timeout(1500)
        out["aivai_paused_by_tour"] = page.evaluate("window.__app.app.plies") == plies_before
        page.screenshot(path=str(SHOTS / "09_przewodnik_w_autogrze.png"))
        page.keyboard.press("Escape")
        wait_phase(page, ("end",), timeout=600)
        out["aivai_seconds"] = time.time() - t0
        out["aivai_result"] = page.inner_text("#end-title") + " | " + page.inner_text("#end-sub")
        page.screenshot(path=str(SHOTS / "10_ai_koniec.png"))

        # demo w pętli: co najmniej 2 partie (natychmiast)
        page.evaluate("window.__app.setSpeed(0)")
        page.evaluate("window.__app.startAI({demo: true, wolf: 'rl', sheep: 'rl'})")
        t0 = time.time()
        while sum(page.evaluate("window.__app.stats()").values()) < 3 and time.time() - t0 < 120:
            page.wait_for_timeout(200)
        out["demo_stats"] = page.evaluate("window.__app.stats()")
        page.screenshot(path=str(SHOTS / "11_demo.png"))
        page.keyboard.press("d")
        out["page_errors"] = errors
        browser.close()
    srv.shutdown()
    out["kept_screenshots"] = keep()
    (RESULTS / "check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    st = out["selftest"]
    print(
        f"selftest w przeglądarce: {'OK' if st['ok'] else 'BŁĄD'} ({st['vectors']} wektorów, "
        f"maks. różnica {st['maxDiff']:.1e}, {st['seconds']:.1f} s)"
    )
    print(f"wilk: {out['wolf_result']} ({out['wolf_summary']}); owce: {out['sheep_result']} ({out['sheep_summary']})")
    print(f"GPU: {out['webgl_renderer']}; błędy strony: {len(errors)}")
    print(json.dumps({k: v for k, v in out.items() if k.startswith("fps")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
