# Wilk i owce: sieć neuronowa od zera

Projekt zaliczeniowy z sieci neuronowych. Sieć neuronowa napisana od zera w NumPy (bez PyTorcha, TensorFlow i scikit-learn) uczy się grać w wilka i owce dwoma sposobami: nadzorowanie, na idealnym rozwiązaniu gry, oraz przez uczenie ze wzmocnieniem (self-play z TD(λ)). W Jupyterze można zagrać z nauczoną siecią.

Główny wniosek: **uczenie nadzorowane daje lepsze oceny losowych pozycji, a uczenie ze wzmocnieniem lepszą grę.** O jakości gracza decyduje to, na jakich pozycjach sieć się uczy, a nie tylko, jak dokładne są cele.

## Najważniejsze wyniki

Owce mają przy idealnej grze wygraną z każdego startu; sprawdzamy, czy sieć grająca owcami utrzyma ją przeciw idealnemu wilkowi (losującemu spośród ruchów optymalnych). Pełne tabele w `docs/sprawozdanie.md` i w notebookach.

| gracz (owce) | przeszukiwanie | utrzymanie wygranej owiec, losowe pozycje testowe | przegrane z idealnym wilkiem |
|---|---|---|---|
| gracz losowy | brak | 45,4% | 1000 / 1000 |
| sieć nadzorowana B_none | brak | 99,4% | 415 / 1000 |
| sieć nadzorowana B_path (wagi pozycji decyzyjnych) | brak | 99,6% | 31 / 1000 |
| sieć nadzorowana B_path_ft | 3 półruchy | 99,9% | 0 / 10 000 |
| sieć RL, TD(0), ziarno 0 (w trzech ziarnach od 0 do 451 / 10 000) | brak | 91,5% | 0 / 10 000 |
| **sieć RL, TD(λ = 0,7) (gracz finalny)** | brak | 93,0% | 2 / 10 000 |

| sieć RL, TD(λ = 0,7), od nowych startów (owce na starcie, wilk gdziekolwiek na wierszach 5 do 8, poza 8 standardowymi) | brak | – | 561 / 4800 |
| sieć nadzorowana B_path30, od tych samych nowych startów | 3 półruchy | – | 1 / 4800 |

Gracz finalny został wybrany na partiach (wybór na 10 000 partii z jednym ziarnem losowania, wynik w tabeli z drugim ziarnem). Wyniki RL bez przeszukiwania mocno zależą od ziarna treningu: λ = 0,7 jest stabilniejsze niż λ = 0, a z przeszukiwaniem na 3 półruchy nie przegrało żadnej partii w żadnym z trzech ziaren. Liczby pochodzą z plików `data/*.json`.

## Wymagania

* macOS, Linux albo Windows;
* [uv](https://docs.astral.sh/uv/) (menedżer środowiska Pythona); uv sam pobierze Pythona 3.12, jeśli go nie ma.

Zależności (NumPy, Matplotlib, ipywidgets, JupyterLab, pytest) instaluje `uv sync`. NumPy na macOS korzysta z Accelerate.

## Instalacja i uruchomienie

```bash
uv sync                 # środowisko i zależności
uv run jupyter lab      # JupyterLab w przeglądarce
```

Na początek otwórz `notebooks/00_zagraj.ipynb` i uruchom wszystkie komórki (*Run All*). Notebook wczytuje gotowe sieci z `data/`; jeśli ich nie ma (np. świeża kopia repozytorium, w której wagi `.npz` nie są śledzone przez gita), sam rozwiązuje grę (ok. 1 s) i trenuje sieć przez self-play (ok. 2 do 3 min). Na Windowsie polecenia są takie same (PowerShell).

Testy i sprawdzenie stylu:

```bash
uv run pytest           # ok. 3 s
uvx ruff check src tests scripts
```

## Prezentacja

Aplikacja do pokazu na żywo (projektor, gra z publicznością) jest w `presentation/`: plansza, gra z finalnym graczem albo z siecią nadzorowaną z przeszukiwaniem, a obok animacja sieci w three.js (aktywacje płyną przez warstwy przy każdym ruchu AI) i ocena idealna z rozwiązania gry. Dodatkowo:

* **AI kontra AI**: na ekranie startowym osobny wybór gracza dla wilka i owiec (sieć RL, sieć nadzorowana z przeszukiwaniem, gracz idealny, gracz losowy); partia toczy się sama z animacją sieci. **Demo w pętli** (klawisz D albo adres `?demo`) gra kolejne partie z losowym polem startowym wilka i liczy wyniki, do puszczenia przed prezentacją.
* **Menu**: cztery zakładki (Gra, Jak sieć decyduje, Drzewo ruchów, Graf gry), „Nowa gra” i ⚙ z szybkością animacji, oceną idealną, demem w pętli, architekturą sieci, resetem widoku, pełnym ekranem i listą skrótów (klawisz ?). Pauza i krok pojawiają się przy scenie sieci tylko wtedy, gdy AI animuje ruch. Ustawienia startu (pole wilka, kto zaczyna, przeciwnik, gracze AI kontra AI) są pod „Więcej opcji”.
* **Własna pozycja** (przycisk na ekranie startowym albo klawisz E): edytor, w którym stawia się wilka i owce gdziekolwiek i wybiera stronę na ruchu. Na żywo widać legalność, wynik z solvera i „nowość” pozycji: czy jest osiągalna ze standardowych startów, czy sieć RL widziała ją w treningu i czy była w danych sieci nadzorowanej, a do tego tabelkę, jak często sieci utrzymują wygraną na podobnych pozycjach. Przyciski losują wilka, pozycję nieosiągalną albo niewidzianą przez sieć RL; gotowe przykłady pokazują nowe starty, z których sieć RL przegrywa (np. wilk na e5, zaczynają owce: 200 / 200 przegranych) i takie, z których wygrywa. Z edytora: gra wilkiem lub owcami, AI kontra AI, drzewo ruchów od tej pozycji, link z pozycją w adresie (`?pos=a1,c1,e1,g1-e5-o`). Dane: `scripts/generalization.py` (`novelty.bin`, bajt na indeks stanu, i `generalization.json`).
* **Drzewo ruchów** (klawisz T): gra ruch po ruchu od startu bieżącej partii. Fokus jako duża plansza, obok wszystkie legalne ruchy z wynikiem z solvera, oceną sieci (−V), znacznikami ★ ruch idealny, 🤖 wybór sieci RL i czerwoną ramką „traci wygraną”, dalej wnuki; nad drzewem klikalna ścieżka od korzenia (partia jest zaznaczona na zielono). Przy każdym ruchu liczba możliwych dalszych partii i udział wygranych owiec, grubość krawędzi ∝ log10 tej liczby. Filtry dla wybranej strony: wszystkie ruchy, strategia sieci RL (tylko jej wybór, przeciwnik wszystkimi ruchami) i strategia idealna; „Gdzie sieć się myli?” skacze do najbliższej pozycji, w której sieć traci wygraną, a „Zagraj od tej pozycji” zaczyna od niej nową grę. Ze startu domyślnego jest 5,5·10³² możliwych partii (z 8 startów 5,9·10³³). Dane: `scripts/export_tree.py` (`tree.bin`, 11,5 MB: log10 liczby partii, log10 wygranych owiec i ruch sieci RL dla każdego indeksu stanu); liczby dla filtrów aplikacja liczy sama dla poddrzewa fokusu. Widok nie wczytuje danych grafu.
* **Graf gry** (klawisz G): cała gra jako graf, w czterech poziomach. A: przegląd warstw (suma wierszy owiec P i strona na ruchu; każdy ruch to warstwa w prawo, więc gra jest skończona) z najdłuższą idealną partią i animacją kolejności solvera. B: wszystkie 1 788 326 osiągalnych pozycji jako punkty WebGL z przybliżaniem, podglądem planszy, rodzicami i dziećmi klikniętej pozycji, jej typem (pewna, decyzyjna, krytyczna, przegrana), ruchem idealnym i ruchem sieci RL oraz nakładkami (idealne partie, pozycje decyzyjne i krytyczne, błędy sieci RL, partie w aplikacji, pozycje widziane przez sieci w treningu). C: strategie jako czytelne grafy: idealne owce przeciw każdemu wilkowi, porównanie ze strategią sieci RL (ruchy tracące wygraną na czerwono) i sieć RL za wilka. D: lejek policzalności od 76 mln ustawień do pozycji z partii rozegranych w aplikacji. Dane eksportuje `scripts/export_graph.py` (ok. 9,6 MB w `presentation/data/graph_*`, razem z rysunkami `docs/figures/graf_*.png`). Dane grafu są wczytywane przy otwarciu widoku i zwalniane przy zamknięciu.
* **Przewodnik „Jak sieć podjęła decyzję”** (klawisz A): 11 kroków po ostatniej decyzji sieci z prawdziwymi liczbami (pozycja, legalne ruchy, kodowanie 65 wejść, warstwy, wyjście i negamax, oceny kandydatów, wybór, ocena idealna, skąd wagi, użyte narzędzia). Wszystko poza omawianym elementem jest przyciemnione. Nawigacja: spacja albo →, ←, Esc. Treść kroków do edycji w `presentation/js/tour_content.js`. Statyczny widok architektury: Shift+A.

```bash
scripts/present.sh      # serwer http://localhost:8000/ i otwarcie przeglądarki, bez internetu
```

* Ściąga dla prowadzących z kolejnością pokazu i skrótami klawiszowymi: `presentation/SCENARIUSZ.md`.
* Sieć i reguły gry są przepisane do JavaScriptu; wagi i dane eksportuje `scripts/export_web.py`. Zgodność z Pythonem (legalne ruchy, koniec gry, wyjście sieci do 10⁻⁶, wybrany ruch, dane z rozwiązania) sprawdza `node presentation/selftest.mjs` (także w pytest) albo strona `?selftest`.
* Sprawdzenie w przeglądarce bez okna (partie kliknięciami, AI kontra AI, demo w pętli, przewodnik w przód i w tył dla obu sieci) z pomiarem klatek na sekundę: `uv run --with playwright python scripts/present_check.py` (najpierw raz `uv run --with playwright playwright install chromium firefox`).
* Sprawdzenie edytora pozycji w Chromium i Firefoksie (pozycja z adresu, losowanie, pozycja końcowa, przykład rozegrany AI kontra AI, przewodnik i drzewo od pozycji nieosiągalnej): `uv run --with playwright python scripts/editor_check.py`.
* Sprawdzenie drzewa ruchów i menu w Chromium i Firefoksie (klawiatura i mysz 8 poziomów w głąb, filtry porównane z Pythonem, „Gdzie sieć się myli?”, „Zagraj od tej pozycji”, menu ⚙ i nakładka ?, pobrane dane i pamięć strony): `uv run --with playwright python scripts/tree_check.py`.
* Sprawdzenie widoku grafu w Chromium i Firefoksie (najechanie, kliknięcie, nakładki, wszystkie poziomy, kl./s): `uv run --with playwright python scripts/graph_check.py`.
* Zrzuty ekranu ze sprawdzeń trafiają do `presentation/screenshots/_all/` (poza repozytorium); kilka najważniejszych jest kopiowanych do `presentation/screenshots/` (lista w `scripts/shots.py`), obok wyników `check.json`, `tree_check.json`, `graph_check.json`.
* Notebook `07_prezentacja` osadza stronę w ramce (serwer musi działać).

## Notebooki

| notebook | zawartość |
|---|---|
| `00_zagraj` | gra z finalnym graczem w wilka i owce oraz z siecią w kółko i krzyżyk |
| `01_siec_od_zera` | teoria (neuron, propagacja wsteczna, straty, SGD, Adam), test gradientu, XOR |
| `02_kolko_i_krzyzyk` | rozgrzewka: minimax, sieć wartości, ocena względem idealnej gry, widget |
| `03_wilk_i_owce_rozwiazanie` | reguły, reprezentacja bitowa, analiza wsteczna, statystyki, idealna partia |
| `04_wilk_i_owce_nadzorowane` | uczenie nadzorowane: cele A i B, wagi, miary, mecze, uogólnianie, błędy |
| `05_wilk_i_owce_przeszukiwanie` | dostrojenie wag, sieć z przeszukiwaniem na d półruchów, weryfikacja na 10 000 partii |
| `06_wilk_i_owce_rl` | uczenie ze wzmocnieniem: self-play, TD(λ), krzywe uczenia, rozrzut między ziarnami, porównanie z nadzorowanym |
| `07_prezentacja` | aplikacja prezentacyjna osadzona w ramce (wymaga `scripts/present.sh`) |

Notebooki 03 do 06 tylko wczytują wyniki z `data/*.json` (są w repozytorium) i wagi, więc wykonują się w kilka sekund; długie obliczenia robią skrypty. Komentarze z wynikami w notebookach są generowane z tych plików (komórki z `display(Markdown(...))`), więc po przeliczeniu nie rozjadą się z tabelami.

## Struktura repozytorium

```
src/wilk/
  nn.py              biblioteka sieci: warstwy, straty, SGD, Adam, Sequential, fit, test gradientu
  tictactoe.py       kółko i krzyżyk: reguły, minimax, kodowanie
  ttt_value.py       sieć wartości kółka i krzyżyka, gracze, ocena
  ttt_widget.py      widget kółka i krzyżyka
  wolfsheep.py       wilk i owce: reguły, reprezentacja bitowa, indeks stanu
  wolfsheep_solve.py analiza wsteczna, osiągalność, dostęp do rozwiązania
  ws_graph.py        graf gry: warstwy, przegląd, typy pozycji, podgrafy strategii (idealnej i sieci)
  ws_tree.py         drzewo ruchów: liczba możliwych partii (też z filtrami), ruch sieci RL dla każdej legalnej pozycji
  ws_novelty.py      nowość pozycji (osiągalna, widziana w treningu) i test uogólniania poza rozkład
  ws_value.py        kodowanie 65 wejść, cele, wagi, gracze, miary (uczenie nadzorowane)
  ws_search.py       sieć + negamax na d półruchów
  ws_td.py           self-play i TD(λ)
  ws_draw.py         rysowanie planszy
  ws_widget.py       widget wilka i owiec
tests/               testy pytest
scripts/             skrypty eksperymentów, wyboru gracza, odtwarzania i sprawozdania
notebooks/           notebooki 00 do 06
data/                wyniki: *.json w repozytorium, wagi *.npz i rozwiązanie gry lokalnie
docs/                szkic sprawozdania i rysunki
presentation/        aplikacja prezentacyjna (HTML + JS + three.js), dane dla przeglądarki, scenariusz pokazu
```

## Odtwarzanie wyników

```bash
scripts/reproduce.sh            # wszystko od zera, ok. 90 min na 4 rdzeniach
scripts/reproduce.sh --quick    # mały budżet, ok. 2 min: sprawdza, czy wszystko się spina
```

Skrypt wykonuje po kolei: rozwiązanie gry, uczenie nadzorowane (`scripts/train_supervised.py`), dostrojenie i przeszukiwanie (`search_experiments.py`, `verify_search.py`), przebiegi TD(λ) po cztery równolegle (`train_td.py`), wybór finalnego gracza i rozrzut między ziarnami (`select_player.py`, `seeds_td.py`), eksport do prezentacji z grafem gry, drzewem ruchów, testem uogólniania i testem zgodności JS (`export_web.py`, `export_graph.py`, `export_tree.py`, `generalization.py`), wykonanie wszystkich notebooków i szkic sprawozdania (`basic_stats.py`, `make_report.py`). Wymaga basha (na Windowsie: Git Bash albo WSL).

Tryb `--quick` zapisuje wyniki pod tymi samymi nazwami co tryb pełny, dlatego uruchamiaj go na czystej kopii repozytorium albo ze zmienną `WILK_DATA` wskazującą pusty katalog (`WILK_DATA=/tmp/wilk scripts/reproduce.sh --quick`). Skrypt odmówi pracy w trybie `--quick`, jeśli w `data/` są już wagi.

## Sprawozdanie

Szkic sprawozdania jest w `docs/sprawozdanie.md` (rysunki w `docs/figures/`). Generuje go `scripts/make_report.py` z plików JSON, więc liczby w tekście zawsze zgadzają się z wynikami. Miejsca do uzupełnienia przez autora są oznaczone `[DO UZUPEŁNIENIA]`.

## Licencja

Kod projektu jest udostępniony na licencji MIT (plik `LICENSE`). Dołączona biblioteka three.js (`presentation/vendor/three/`) ma własną licencję MIT w `presentation/vendor/three/LICENSE`.
