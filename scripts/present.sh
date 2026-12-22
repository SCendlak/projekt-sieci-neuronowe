#!/usr/bin/env bash
# Prezentacja na żywo: lokalny serwer HTTP z katalogu presentation/ i przeglądarka.
#   scripts/present.sh            (port 8000)
#   PORT=8080 scripts/present.sh
# Strona działa bez internetu (three.js jest w presentation/vendor). Zakończ: Ctrl+C.
set -euo pipefail
cd "$(dirname "$0")/../presentation"
PORT="${PORT:-8000}"
URL="http://localhost:${PORT}/"
(
    sleep 1
    if command -v open > /dev/null; then open "$URL"
    elif command -v xdg-open > /dev/null; then xdg-open "$URL"
    else echo "Otwórz w przeglądarce: $URL"
    fi
) &
echo "Prezentacja: $URL (test zgodności: ${URL}?selftest)"
exec uv run python -m http.server "$PORT" --bind 127.0.0.1
