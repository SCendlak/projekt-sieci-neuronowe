@echo off
rem Prezentacja projektu w przegladarce: kliknij dwa razy. Zamknij to okno, zeby zakonczyc.
chcp 65001 > nul
cd /d "%~dp0Now\presentation"
where uv > nul 2> nul
if %errorlevel%==0 (
    uv run --no-project python serve.py
) else (
    where py > nul 2> nul && (py -3 serve.py) || (
        echo Brak uv i Pythona. Zainstaluj uv: https://docs.astral.sh/uv/
        pause
    )
)
