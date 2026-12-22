"""Sprawdzenie aplikacji prezentacyjnej w przeglądarce bez okna (Playwright, Chromium).

1. ``?selftest``: zgodność JS z Pythonem w przeglądarce.
2. Partia za wilka (przeciw sieci RL) i za owce (przeciw sieci nadzorowanej z przeszukiwaniem),
   rozgrywane kliknięciami w pola planszy.
3. Zrzuty ekranu do ``presentation/screenshots/`` i pomiar klatek na sekundę w trakcie animacji.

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

ROOT = Path(__file__).resolve().parents[1] / "presentation"
SHOTS = ROOT / "screenshots"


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
                page.screenshot(path=str(SHOTS / shots.pop("animation")))
                if "architecture" in shots:
                    page.keyboard.press("a")
                    page.wait_for_timeout(400)
                    page.screenshot(path=str(SHOTS / shots.pop("architecture")))
                    page.keyboard.press("a")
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


def main() -> None:
    SHOTS.mkdir(exist_ok=True)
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
        out["page_errors"] = errors
        browser.close()
    srv.shutdown()
    (SHOTS / "check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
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
