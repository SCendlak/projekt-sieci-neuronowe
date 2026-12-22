"""Sprawdzenie edytora pozycji w przeglądarce (Chromium i Firefox, Playwright).

Scenariusz: pozycja z adresu ``?pos=`` (owce na starcie, wilk na e5), etykiety nowości,
trzy przyciski losowania, pozycja końcowa (akcje wyłączone), przykład „sieć się gubi”
rozegrany jako AI kontra AI do końca, przewodnik po decyzji sieci w grze od nowej pozycji
i drzewo ruchów otwarte z edytora. Liczy błędy strony; zrzuty do ``presentation/screenshots/_all``.

    uv run --with playwright python scripts/editor_check.py
"""

from __future__ import annotations

import json
import sys
import time

from playwright.sync_api import sync_playwright
from present_check import serve

from shots import RESULTS, SHOTS, keep, prepare

POS = "a1,c1,e1,g1-e5-o"


def wait(page, expr: str, timeout: float = 60) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if page.evaluate(expr):
            return
        page.wait_for_timeout(50)
    raise TimeoutError(expr)


def run(browser_name: str, base: str, pw) -> dict:
    out: dict = {"browser": browser_name, "errors": []}
    browser = getattr(pw, browser_name).launch()
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    page.on("pageerror", lambda e: out["errors"].append(str(e)))
    page.on("console", lambda m: m.type == "error" and out["errors"].append(m.text))
    tag = "" if browser_name == "chromium" else f"{browser_name}_"

    page.goto(f"{base}?test&pos={POS}")
    wait(page, "window.__app && window.__app.editor.view().active && !!window.__app.editor.view().novelty")
    page.wait_for_timeout(300)
    status = page.inner_text("#editor .ed-status")
    out["pos_from_url"] = page.evaluate("window.__app.editor.view().state")
    out["status_e5"] = status
    out["unreachable_tag"] = "nieosiągalna" in status
    out["gen_table"] = page.inner_text("#editor .ed-gen")
    page.screenshot(path=str(SHOTS / f"{tag}editor.png"))

    for kind in ("wolf", "unreach", "unseen"):
        page.click(f'#editor [data-rand="{kind}"]')
        page.wait_for_timeout(150)
        st = page.inner_text("#editor .ed-status")
        out[f"random_{kind}_legal"] = "✖" not in st
        if kind == "unreach":
            out["random_unreach_tag"] = "nieosiągalna" in st
        if kind == "unseen":
            out["random_unseen_tag"] = "sieć RL jej nie widziała" in st

    # pozycja końcowa: wilk na dolnym wierszu, akcje wyłączone
    page.evaluate("window.__app.editor.view().set({ sheep: 0xf0000000 >>> 0, wolf: 0, turn: 1 })")
    out["terminal_disabled"] = page.evaluate("document.querySelector('#editor [data-act=sheep]').disabled")
    out["terminal_status"] = page.inner_text("#editor .ed-status")

    # przykład „sieć się gubi”, AI kontra AI do końca
    page.click("#editor .ex-gubi >> nth=0")
    ex = page.evaluate("window.__app.editor.view().state")
    page.evaluate("window.__app.setSpeed(0)")
    page.click('#editor [data-act="ai"]')
    wait(page, "window.__app.phase() === 'end'", 120)
    out["example_state"] = ex
    out["example_game_end"] = page.inner_text("#end-title")

    # gra człowieka (wilk) od pozycji z edytora, przewodnik po ruchu sieci owiec
    page.evaluate(f"window.__app.editor.open({json.dumps(ex)})")
    page.click('#editor [data-act="wolf"]')
    wait(page, "window.__app.phase() === 'human'")
    start_idx = page.evaluate("window.__app.index(window.__app.app.startState)")
    out["game_from_editor_start_ok"] = start_idx == page.evaluate(f"window.__app.index({json.dumps(ex)})")
    moves = page.evaluate("window.__app.legal()")
    page.click(f'.cell[data-sq="{moves[0][0]}"]')
    page.click(f'.cell[data-sq="{moves[0][1]}"]')
    wait(page, "window.__app.phase() === 'human' || window.__app.phase() === 'end'", 60)
    page.keyboard.press("a")
    page.wait_for_timeout(300)
    n = page.evaluate("window.__app.tour.count()")
    for _ in range(n - 1):
        page.keyboard.press("ArrowRight")
        page.wait_for_timeout(120)
    out["tour_steps_from_editor"] = n
    out["tour_last_step"] = page.evaluate("window.__app.tour.step()")
    page.keyboard.press("Escape")

    # drzewo ruchów z edytora od pozycji nieosiągalnej
    page.keyboard.press("e")
    page.evaluate(f"window.__app.editor.view().set({json.dumps(ex)})")
    page.click('#editor [data-act="tree"]')
    wait(page, "window.__app.tree.view().active && window.__app.tree.view().loaded")
    page.wait_for_timeout(600)
    focus = page.evaluate("window.__app.tree.view().focusIdx()")
    out["tree_focus_ok"] = focus == page.evaluate(f"window.__app.index({json.dumps(ex)})")
    out["tree_children"] = page.locator("#tree-view .t-nodes > *").count()
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(400)
    out["tree_depth_after_right"] = page.evaluate("window.__app.tree.view().path.length")
    page.screenshot(path=str(SHOTS / f"{tag}tree_editor.png"))

    # kodowanie ?pos= w obie strony
    out["pos_roundtrip"] = page.evaluate(
        """async () => { const m = await import('./js/editor.js');
        return m.encodePos(m.decodePos('a1,c1,e1,g1-e5-o')) === 'a1,c1,e1,g1-e5-o'; }"""
    )
    browser.close()
    return out


def main() -> None:
    prepare()
    srv, base = serve()
    results = []
    with sync_playwright() as pw:
        for name in ("chromium", "firefox"):
            try:
                results.append(run(name, base, pw))
            except Exception as e:  # noqa: BLE001
                results.append({"browser": name, "failed": repr(e)})
    srv.shutdown()
    (RESULTS / "editor_check.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    keep()
    ok = True
    for r in results:
        checks = {k: v for k, v in r.items() if isinstance(v, bool)}
        bad = [k for k, v in checks.items() if not v]
        n_err = len(r.get("errors", []))
        print(r["browser"], "BŁĄD" if r.get("failed") else "", r.get("failed", ""), "błędy strony:", n_err)
        print("  nieudane:", bad or "brak", "| przykład:", r.get("example_game_end"))
        ok &= not r.get("failed") and not bad and not r.get("errors")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
