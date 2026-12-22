#!/usr/bin/env bash
# Odtworzenie wszystkich wyników projektu od zera.
#
#   scripts/reproduce.sh            pełny tryb
#   scripts/reproduce.sh --quick    mały budżet (kilka minut), sprawdza, czy wszystko się spina
#
# Kolejność: solver -> uczenie nadzorowane -> przeszukiwanie i weryfikacja -> TD(λ)
#            -> wybór finalnego gracza -> wykonanie wszystkich notebooków -> sprawozdanie.
#
# Szacowany czas pełnego trybu na MacBooku z Apple M (4 rdzenie wydajnościowe):
#   solver 1 s, nadzorowane ok. 16 min, przeszukiwanie ok. 7 min, weryfikacja ok. 1 min,
#   TD(λ) ok. 25 min (4 przebiegi równolegle po ok. 20 min), zestawienie TD ok. 12 min,
#   wybór gracza ok. 3 min, notebooki ok. 1 min, sprawozdanie ok. 30 s. Razem ok. 65-70 min.
#
# Wyniki trafiają do data/ (albo do katalogu z WILK_DATA). Tryb --quick nadpisuje
# pliki pod tymi samymi nazwami, dlatego uruchamiaj go na czystej kopii repozytorium
# albo z WILK_DATA wskazującym na pusty katalog.
set -euo pipefail

QUICK=0
if [[ "${1:-}" == "--quick" ]]; then
    QUICK=1
fi

cd "$(dirname "$0")/.."
DATA="${WILK_DATA:-data}"
mkdir -p "$DATA"

if [[ $QUICK == 1 && -z "${WILK_DATA:-}" ]] && compgen -G "$DATA/*.npz" > /dev/null; then
    echo "W $DATA są już wagi .npz. Tryb --quick nadpisałby wyniki." >&2
    echo "Uruchom na czystej kopii repozytorium albo ustaw WILK_DATA na pusty katalog." >&2
    exit 1
fi

step() { echo; echo "=== $* ($(date +%H:%M:%S))"; }
T0=$(date +%s)

step "0/8 środowisko"
uv sync

if [[ $QUICK == 1 ]]; then
    Q="--quick"
    VERIFY_GAMES=200
    TD_GAMES_SUMMARY="--games 24 --depths 1,3"
    TD_VERIFY="--games 200 --full-games 24"
else
    Q=""
    VERIFY_GAMES=10000
    TD_GAMES_SUMMARY=""
    TD_VERIFY=""
fi

step "1/8 rozwiązanie gry (analiza wsteczna)"
uv run python -c "from wilk.wolfsheep_solve import load_solution; load_solution(verbose=True)"

step "2/8 uczenie nadzorowane"
uv run python -u scripts/train_supervised.py $Q

step "3/8 dostrojenie i przeszukiwanie"
uv run python -u scripts/search_experiments.py $Q
uv run python -u scripts/verify_search.py --games $VERIFY_GAMES

step "4/8 TD(λ): cztery przebiegi równolegle"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pids=()
for spec in "0:lam0:" "0.7:lam0.7:" "1:lam1:" "0.7:lam0.7_nocut:--no-cut"; do
    IFS=: read -r lam tag extra <<< "$spec"
    uv run python -u scripts/train_td.py run --lam "$lam" --tag "$tag" $extra $Q > "$DATA/td_$tag.log" 2>&1 &
    pids+=($!)
done
for pid in "${pids[@]}"; do
    wait "$pid"
done
tail -n 1 "$DATA"/td_lam*.log
unset VECLIB_MAXIMUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS

step "5/8 TD(λ): zestawienie i weryfikacja"
uv run python -u scripts/train_td.py summary --tags lam0,lam0.7,lam1,lam0.7_nocut $TD_GAMES_SUMMARY
uv run python -u scripts/train_td.py verify --tags lam0,lam0.7,lam1 $TD_VERIFY

step "6/8 wybór finalnego gracza"
uv run python -u scripts/select_player.py $Q

step "7/8 wykonanie notebooków"
for nb in notebooks/0*.ipynb; do
    echo "--- $nb"
    if ! uv run jupyter nbconvert --execute --to notebook --inplace "$nb" > "$DATA/nbconvert.log" 2>&1; then
        tail -n 30 "$DATA/nbconvert.log" >&2
        echo "BŁĄD w $nb" >&2
        exit 1
    fi
done

step "8/8 liczby podstawowe i szkic sprawozdania"
uv run python -u scripts/basic_stats.py
uv run python -u scripts/make_report.py

echo
echo "Gotowe w $(( ($(date +%s) - T0) / 60 )) min $(( ($(date +%s) - T0) % 60 )) s."
