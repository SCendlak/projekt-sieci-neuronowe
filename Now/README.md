# Wilk i owce, wersja Now: PyTorch tokiem zajęć

Sieć neuronowa ucząca się gry w wilka i owce, zbudowana w PyTorchu (ze scikit-learn tam, gdzie się przydaje). Notebooki idą w kolejności tematów z zajęć z sieci neuronowych i deep learningu. Poprzednia wersja (sieć napisana od zera w NumPy, aplikacja prezentacyjna, sprawozdanie) jest w `../old/`.

## Prezentacja

Dwa kliknięcia: `Prezentacja.bat` (Windows) albo `Prezentacja.command` (macOS) w głównym katalogu repozytorium otwiera aplikację w przeglądarce. Potrzebny jest uv albo Python 3. Na macOS, gdy repozytorium pobrano jako ZIP z przeglądarki, Gatekeeper zablokuje niepodpisany skrypt; wtedy w Terminalu `bash Prezentacja.command` albo Ustawienia systemowe, Prywatność i ochrona, „Otwórz mimo to”. Po `git clone` blokady nie ma. Wagi z PyTorcha przenosi do aplikacji `scripts/web_export.py all`. Przycisk „📚 Materiały” w aplikacji otwiera notebooki (HTML z wynikami), ściągę, słownik, opis stacku i sprawozdanie; odświeża je `scripts/build_materials.py`.

## Uruchomienie

```bash
cd Now
uv sync
uv run jupyter lab notebooks/
uv run pytest -q
```

Rozwiązanie gry (`data/wo_solution.npz`, ok. 1 s) liczy się samo przy pierwszym użyciu.

## Pakiet `wio`

| moduł | zawartość |
|---|---|
| `wolfsheep` | reguły gry i indeks stanu |
| `solver` | pełne rozwiązanie gry analizą wsteczną (nauczyciel i sędzia) |
| `game` | kodowanie stanu (wektor 65 liczb i obraz 3 × 8 × 8), dane, ruchy, gracze bez sieci, partie |
| `nets` | sieci wartości w PyTorchu (`ValueMLP`, `ValueCNN`), wybór ruchu, miary, gracz sieciowy |
| `train` | pętla treningowa: `DataLoader`, epoki, walidacja, early stopping, L2, harmonogram kroku |
| `td` | self-play i TD(λ): λ-zwroty, bufor powtórek, `TDTrainer` |
| `search` | przeszukiwanie negamax na zadaną głębokość z siecią jako oceną liści |
| `widget` | gra w Jupyterze (ipywidgets) z wybranym przeciwnikiem |
| `draw` | rysowanie planszy |

## Notebooki

| notebook | temat | co robimy na wilku i owcach |
|---|---|---|
| `00_prezentacja` | jedna strona | najważniejsze wyniki w jednej tabeli i gra z graczem finalnym |
| `01_architektura` | architektura | pozycja jako tensor, warstwa ręcznie i przez `nn.Linear`, `ValueMLP`, model liniowy kontra sieć |
| `02_uczenie` | uczenie | cele A i B, wagi pozycji decyzyjnych, early stopping, metryki, partie z idealnym wilkiem |
| `03_optymalizacja_regularyzacja` | optymalizacja i regularyzacja | SGD, momentum, Adam, przeuczenie (czy jest i jak to sprawdzić), wybór λ dla L2, dropout, ensemble |
| `04_konwolucje` | konwolucje | plansza jako obraz, padding i pooling na krawędzi planszy, `ValueCNN` kontra `ValueMLP` |
| `05_reprezentacje` | reprezentacje | embedding pozycji, autoenkoder, enkoder zamrożony, fine-tuning |
| `06_rl_markow` | Markow i RL | łańcuch Markowa, Bellman, TD(λ) przez self-play, wybór λ, przeszukiwanie, nowe starty |

## Najważniejsze wyniki

Owce (sieć) przeciw idealnemu wilkowi, 1000 partii, 95% przedział Wilsona dla odsetka przegranych:

| model | przegrane / 1000 | przedział |
|---|---|---|
| cel A bez wag (02) | 1000 | |
| cel B, wagi ×30 (02) | 78 | 6,3% do 9,6% |
| MLP po optymalizacji (03) | 28 | 1,9% do 4,0% |
| ensemble trzech MLP (03) | 4 | 0,16% do 1,0% |
| CNN, pierwsza wersja (04) | 73 | 5,8% do 9,1% |
| CNN po douczeniu (04) | 7 | 0,3% do 1,4% |
| TD(λ = 0,4), self-play bez solvera (06) | 0 | 0,0% do 0,4% |
| zespół trzech MLP + przeszukiwanie 3 półruchów (06) | 0 | 0,0% do 0,4% |

Model nadzorowany nie jest przeuczony, a L2 i dropout tylko pogarszały wynik (λ = 0). Szczegóły i uzasadnienia w `docs/sprawozdanie.md`.

## Skrypty

* `scripts/td_runs.py grid --workers 3`: siatka TD(λ), 5 wartości λ × 3 ziarna po 1,5 mln partii (ok. 3 h na 3 rdzeniach), wyniki w `data/td/` (poza repozytorium);
* `scripts/td_runs.py final`: wybór λ na walidacji, test, przeszukiwanie na 1 do 3 półruchów, nowe starty; zapisuje `data/06_rl.json`, `data/td_rl.pt` i `data/final_player.json`.

## Dokumentacja

* `docs/sciaga.md`: jedna strona dla prezentujących: pojęcia i kroki budowy sieci;
* `docs/sprawozdanie.md`: sprawozdanie z wynikami wszystkich notebooków;
* `docs/stack.md`: wybrany stos technologiczny i dlaczego;
* `docs/slownik.md`: słownik pojęć.
