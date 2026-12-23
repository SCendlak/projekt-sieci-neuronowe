"""Materiały do prezentacji: notebooki i dokumenty jako statyczny HTML w Now/presentation/materialy.

Aplikacja w przeglądarce otwiera je przyciskiem „Materiały”. Notebooki są zapisane z wynikami
(wykresy, tabele), więc nie trzeba Jupytera; widgety w HTML nie działają, do gry jest aplikacja.

    cd Now && uv run python scripts/build_materials.py
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import mistune
import nbformat
from nbconvert import HTMLExporter

NOW = Path(__file__).resolve().parents[1]
OUT = NOW / "presentation" / "materialy"

DOCS = [
    ("sciaga", "Ściąga", "pojęcia i kroki budowy sieci na jednej stronie"),
    ("slownik", "Słownik pojęć", "wszystkie pojęcia z projektu"),
    ("stack", "Stack technologiczny", "czego użyliśmy i dlaczego"),
    ("sprawozdanie", "Sprawozdanie", "pełny opis z wynikami"),
]

CSS = """
body { font: 16px/1.55 system-ui, sans-serif; max-width: 980px; margin: 2rem auto; padding: 0 1.2rem;
       color: #1d2330; background: #fff; }
h1, h2, h3 { line-height: 1.25; } h1 { font-size: 1.9rem; } h2 { margin-top: 2rem; border-bottom: 1px solid #ddd; }
table { border-collapse: collapse; margin: 1rem 0; }
td, th { border: 1px solid #ccd; padding: .35rem .6rem; vertical-align: top; }
th { background: #eef1f6; } code { background: #f2f4f8; padding: .1rem .3rem; border-radius: 3px; }
pre code { display: block; padding: .8rem; overflow-x: auto; } a { color: #2a56c6; }
nav.back { margin-bottom: 1.5rem; } .list li { margin: .45rem 0; } .muted { color: #667; }
"""


def page(title: str, body: str, back: bool = True) -> str:
    nav = '<nav class="back"><a href="index.html">← materiały</a></nav>' if back else ""
    return (
        f'<!doctype html><html lang="pl"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
        f'<meta name="viewport" content="width=device-width, initial-scale=1"><style>{CSS}</style>'
        '<script>window.MathJax={tex:{inlineMath:[["$","$"]],displayMath:[["$$","$$"]]}};</script>'
        '<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>'
        f"</head><body>{nav}{body}</body></html>"
    )


def notebook_title(nb) -> str:
    for c in nb.cells:
        if c.cell_type == "markdown":
            m = re.search(r"^#\s+(.+)$", c.source, re.M)
            if m:
                return m.group(1).strip()
    return ""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    exporter = HTMLExporter(template_name="lab")
    nb_items = []
    for path in sorted((NOW / "notebooks").glob("0*.ipynb")):
        nb = nbformat.read(path, as_version=4)
        title = notebook_title(nb) or path.stem
        body, _ = exporter.from_notebook_node(nb, resources={"metadata": {"name": title}})
        (OUT / f"{path.stem}.html").write_text(body, encoding="utf-8")
        nb_items.append((path.stem, title))
        print("notebook", path.name, flush=True)

    md = mistune.create_markdown(plugins=["table", "math"], escape=False)
    doc_items = []
    for stem, title, desc in DOCS:
        src = NOW / "docs" / f"{stem}.md"
        if not src.exists():
            continue
        text = src.read_text(encoding="utf-8")
        (OUT / f"{stem}.html").write_text(page(title, md(text)), encoding="utf-8")
        doc_items.append((stem, title, desc))
        print("dokument", src.name, flush=True)

    li = lambda href, title, desc="": (  # noqa: E731
        f'<li><a href="{href}.html" target="_blank">{html.escape(title)}</a>'
        + (f' <span class="muted">: {html.escape(desc)}</span>' if desc else "")
        + "</li>"
    )
    body = (
        "<h1>Wilk i owce: materiały</h1>"
        '<p class="muted">Notebooki zapisane z wynikami. Widgetów nie da się tu uruchomić; do gry jest aplikacja.</p>'
        "<h2>Dokumenty</h2><ul class='list'>" + "".join(li(s, t, d) for s, t, d in doc_items) + "</ul>"
        "<h2>Notebooki</h2><ul class='list'>" + "".join(li(s, t) for s, t in nb_items) + "</ul>"
    )
    (OUT / "index.html").write_text(page("Materiały", body, back=False), encoding="utf-8")
    sizes = sum(p.stat().st_size for p in OUT.iterdir()) / 2**20
    print(json.dumps({"pliki": len(list(OUT.iterdir())), "MB": round(sizes, 1)}), flush=True)


if __name__ == "__main__":
    main()
