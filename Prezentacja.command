#!/bin/bash
# Prezentacja projektu w przeglądarce: kliknij dwa razy (macOS). Zamknij okno Terminala, żeby zakończyć.
cd "$(dirname "$0")/Now/presentation" || exit 1
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
if command -v uv > /dev/null; then
    exec uv run --no-project python serve.py
elif command -v python3 > /dev/null; then
    exec python3 serve.py
else
    echo "Brak uv i Pythona 3. Zainstaluj uv: https://docs.astral.sh/uv/"
    read -r
fi
