# Stack technologiczny i dlaczego taki

Projekt ma trzy części o różnych wymaganiach:
1. Rozwiązanie gry: obliczenia na 2,3 mln stanów, operacje bitowe na tablicach.
2. Sieci neuronowe: trening na 1,3 mln pozycji, kilka architektur, porównania.
3. Część do pokazania: notebooki z tekstem i wykresami, gra z siecią.

Wybór narzędzi wynika z tego podziału.

## Narzędzia

| warstwa | narzędzie (wersja z `uv.lock`) | do czego | dlaczego |
|---|---|---|---|
| język | Python 3.12 | cały projekt | standard w uczeniu maszynowym, wszystkie biblioteki poniżej są pythonowe |
| środowisko | uv | instalacja Pythona i zależności, uruchamianie (`uv sync`, `uv run`) | jedno polecenie odtwarza dokładnie te same wersje na macOS i Windows (plik `uv.lock`); szybsze i prostsze niż pip z venv albo conda |
| sieci | PyTorch 2.16 | modele (`nn.Module`), autograd, optymalizatory, `Dataset` i `DataLoader` | biblioteka, na której opiera się kurs; kod sieci jest zwykłym Pythonem, więc łatwo go czytać w notebooku i podglądać tensory po drodze |
| klasyczne uczenie maszynowe | scikit-learn 1.10 | regresja logistyczna jako punkt odniesienia, PCA, t-SNE, metryki (macierz pomyłek, F1) | gotowe, sprawdzone implementacje; nie ma sensu pisać ich w PyTorchu |
| obliczenia na tablicach | NumPy 2.5 | reguły gry, indeks stanu, analiza wsteczna, kodowanie pozycji | solver to operacje na całych tablicach indeksów i masek bitowych, a nie gradienty; NumPy robi to bez narzutu PyTorcha i bez kopiowania na urządzenie |
| tabele | pandas 3.1 | tabele wyników w notebookach | czytelne wyświetlanie porównań |
| wykresy | Matplotlib 3.11 | krzywe uczenia, plansze, mapy cech, PCA | standard, działa w notebooku bez serwera |
| notebooki | JupyterLab 4.7, ipywidgets 8.1 | treść projektu, gra z siecią w notebooku | forma wymagana przy zaliczeniu; widgety dają klikalną planszę bez osobnej aplikacji |
| testy i styl | pytest 9.2, ruff | testy pakietu `wio`, lint i formatowanie | testy pilnują, że reguły, kodowanie i zapis modeli działają tak samo na obu komputerach |
| wersjonowanie | git, GitHub | historia, wymiana pracy między komputerami | dwa komputery pracują na jednym repozytorium |

Wersja wcześniejsza (katalog `old/`) miała sieć napisaną od zera w NumPy i aplikację prezentacyjną w przeglądarce (HTML, JavaScript, three.js). Wersja `Now` zastępuje własną bibliotekę sieci PyTorchem, a resztę (reguły, solver, rysowanie) przejmuje bez zmian.

## Sprzęt: CPU czy GPU

Trening liczy się na MacBooku Pro M2 (PyTorch obsługuje GPU Apple przez backend MPS), a na komputerze z Windows na CPU.

Urządzenie wybieramy pomiarem: każdy notebook z treningiem liczy na początku czas jednej epoki na CPU i na MPS i bierze szybsze. Funkcja `get_device` w pakiecie wybiera kolejno CUDA, MPS i CPU, a notebook nadpisuje ten wybór wynikiem pomiaru.

Sieć `ValueMLP` ma niecałe 17 tys. wag, więc paczka 256 pozycji to bardzo mało pracy, a przy tak małych operacjach dużą część czasu zabiera samo wysłanie zadania na GPU. Dla niej zwykle wygrywało CPU: 6 do 7 s na epokę wobec 15 do 17 s na MPS, a przy ponownym wykonaniu 13,9 s wobec 15,3 s. Raz, przy obciążonym komputerze, MPS wypadło nieco lepiej (20,8 s wobec 22,7 s). Sieć konwolucyjna `ValueCNN` wykonuje na pozycję wielokrotnie więcej mnożeń, bo każde jądro liczy się na 64 polach planszy, i dla niej wygrało MPS w obu pomiarach: 42 s na epokę wobec 57 s na CPU, a przy ponownym wykonaniu 22,5 s wobec 58,5 s.

## Czego nie wybraliśmy

| alternatywa | dlaczego nie |
|---|---|
| TensorFlow / Keras | kurs prowadzony jest w PyTorchu; Keras ukrywa pętlę treningową, a tu chcemy ją pokazać |
| PyTorch Lightning, fastai | dodatkowa warstwa nad pętlą treningową; przy jednej prostej pętli (`wio.train`) tylko utrudnia pokazanie, co się dzieje w epoce |
| JAX | mniejsza popularność na zajęciach, inny styl pisania (funkcje czyste), brak korzyści przy tak małych sieciach |
| własna biblioteka w NumPy | była w wersji `old/`; dobra do pokazania propagacji wstecznej od środka, ale PyTorch daje autograd, gotowe warstwy (konwolucje) i optymalizatory bez ryzyka błędów we własnym kodzie |
| conda, pip z venv | uv robi to samo jednym narzędziem i z plikiem blokady wersji |
| GPU w chmurze (Colab) | dane i modele są małe, laptop wystarcza; brak zależności od internetu i limitów czasu |

## Struktura kodu

* `src/wio/`: pakiet z kodem wspólnym dla notebooków (reguły, solver, kodowanie, modele, pętla treningowa, TD(λ), widget).
* `notebooks/`: treść projektu w kolejności tematów.
* `data/`: wyniki (`*.json`) i wagi (`*.pt`) w repozytorium; rozwiązanie gry i podział danych liczą się lokalnie (ok. 1 s).
* `tests/`: testy pytest.
* `docs/`: słownik pojęć, ten opis i sprawozdanie.
