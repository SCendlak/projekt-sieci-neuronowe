"""Lokalny serwer prezentacji: otwiera przeglądarkę i serwuje aplikację webową.

Pliki są szukane najpierw w ``Now/presentation`` (modele z PyTorcha i podmienione teksty),
potem w ``old/presentation`` (kod aplikacji, three.js, dane o grafie gry). Bez zależności
poza biblioteką standardową. Uruchamiany przez ``Prezentacja.bat`` lub ``Prezentacja.command``.
"""

from __future__ import annotations

import functools
import http.server
import socket
import sys
import threading
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAYERS = [HERE, HERE.parents[1] / "old" / "presentation"]
SKIP = {"serve.py"}


class Handler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path: str) -> str:
        rel = Path(super().translate_path(path)).relative_to(HERE)
        for root in LAYERS:
            cand = root / rel
            if rel.name not in SKIP and (cand.is_file() or (cand.is_dir() and (cand / "index.html").exists())):
                return str(cand)
        return str(LAYERS[-1] / rel)

    def log_message(self, *args) -> None:  # cisza w konsoli
        pass


def free_port(start: int = 8000) -> int:
    for port in range(start, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("brak wolnego portu")


def main() -> None:
    port = free_port()
    url = f"http://127.0.0.1:{port}/"
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(HERE)))
    print(f"Prezentacja: {url}\nZamknij to okno (albo Ctrl+C), żeby zakończyć.", flush=True)
    threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
