# Wilk i owce: sieć neuronowa w PyTorchu, od architektury do uczenia ze wzmocnieniem

**Autor:** [DO UZUPEŁNIENIA: imię i nazwisko, numer albumu]
**Uczelnia, kierunek:** [DO UZUPEŁNIENIA]
**Przedmiot i prowadzący:** [DO UZUPEŁNIENIA]
**Data:** [DO UZUPEŁNIENIA]

> Wszystkie liczby pochodzą z plików JSON w katalogu `data/`, zapisanych przez notebooki i skrypty.

## Streszczenie

Uczymy sieć neuronową oceniać pozycje w grze wilk i owce i wybierać na tej podstawie ruchy. Grę rozwiązujemy całkowicie analizą wsteczną, więc dla każdej pozycji znamy prawdziwy wynik: solver jest jednocześnie nauczycielem (uczenie nadzorowane) i sędzią (ocena gry). Projekt idzie kolejnością tematów kursu: architektura sieci, uczenie, optymalizacja i regularyzacja, konwolucje, reprezentacje, a na końcu procesy Markowa i uczenie ze wzmocnieniem. Kod jest w PyTorchu, scikit-learn służy za punkt odniesienia (regresja logistyczna, PCA, metryki).

Najważniejsze wyniki:

* Model liniowy nie odróżnia pozycji wygranych przez owce od przegranych (0% trafień w tej klasie), sieć z ReLU tak. Bez nieliniowości rzadkiej klasy nie da się rozpoznać.
* Sama dokładność znaku wprowadza w błąd: reguła „zawsze wygrywa wilk” ma 93,4%. Liczy się utrzymanie wygranej owiec w pozycjach decyzyjnych i wynik partii z idealnym wilkiem.
* Cel B (znak i odległość do końca) oraz wagi pozycji decyzyjnych ×30 zmniejszyły liczbę przegranych partii owcami z 1000 na 1000 (cel A bez wag) do 78 na 1000.
* Sieć nie jest przeuczona: miary na treningu i teście różnią się o ułamki punktu procentowego, a 97,2% pozycji testowych ma dziecko w zbiorze treningowym. Regularyzacja L2 i dropout tylko pogarszały wynik, więc wybraliśmy λ = 0 i dropout 0, a rozstrzygnęły to trzy ziarna i próg na rozrzut.
* Dłuższy trening z harmonogramem kroku i ensemble trzech sieci zmniejszyły liczbę przegranych z 83 do 4 na 1000 partii (przedział Wilsona 0,16% do 1,0%).
* Sieć konwolucyjna o podobnej liczbie parametrów była w pierwszej wersji niedouczona (73 przegrane na 1000). Po douczeniu z łagodniejszym harmonogramem kroku przegrywa 7 na 1000, mniej niż pojedyncza sieć w pełni połączona (28).
* Uczenie ze wzmocnieniem (TD(λ) przez self-play, bez solvera) daje gorsze oceny losowych pozycji niż uczenie nadzorowane, ale gra lepiej: sieć λ = 0,4 nie przegrała żadnej z 1000 partii z idealnym wilkiem, także bez przeszukiwania, i lepiej radzi sobie z nieznanymi startami (10 wobec 97 przegranych na 2400).

## 1. Wstęp i cel

Wilk i owce to gra dwuosobowa na ciemnych polach szachownicy. Cztery owce idą po skosie tylko do przodu i próbują zamknąć wilka; wilk chodzi po skosie w dowolną stronę i próbuje przejść przez ich linię. Nikt nikogo nie bije. Gra jest na tyle mała, że da się ją rozwiązać w całości, i na tyle duża, że sieć nie zapamięta jej w całości. To dobre pole do porównania metod, bo dla każdej decyzji sieci znamy poprawną odpowiedź.

Cele:

1. zbudować sieć wartości w PyTorchu i pokazać na niej po kolei tematy kursu, zawsze na przykładzie tej gry;
2. porównać warianty (cele uczenia, wagi przykładów, optymalizatory, regularyzację, architektury) tymi samymi miarami: pozycyjnymi i w partiach z idealnym przeciwnikiem;
3. nauczyć sieć gry bez solvera, przez self-play i TD(λ), i porównać z uczeniem nadzorowanym;
4. udostępnić grę z siecią w Jupyterze (ipywidgets).

Stos technologiczny i powody jego wyboru opisuje `docs/stack.md`, a pojęcia używane w projekcie `docs/slownik.md`.

## 2. Gra, reprezentacja i rozwiązanie

**Reguły.** Plansza 8×8, gra tylko na 32 ciemnych polach. Wiersz 0 to strona owiec, wilk startuje w wierszu 7 na jednym z czterech ciemnych pól. Wilk wygrywa, gdy dojdzie do wiersza 0; strona bez legalnego ruchu przegrywa. Kto zaczyna, jest parametrem, więc startów jest osiem.

**Indeks stanu.** Zbiór pól owiec numerujemy w kombinatorycznym systemie liczbowym, co z polem wilka i stroną na ruchu daje 2 301 440 indeksów. Z ośmiu startów osiągalnych jest 1 788 326 stanów, w tym 1 665 174 nieterminalnych: to są dane uczące.

**Rozwiązanie.** Każdy ruch owcy zwiększa sumę numerów wierszy owiec, a ruch wilka jej nie zmienia, więc gra jest skończona, nie ma remisów, a stany da się uporządkować tak, że dzieci zawsze są „dalej” od rodzica. Analiza wsteczna po tym porządku daje dla każdego stanu wynik $v = \pm 1$ z perspektywy strony na ruchu i liczbę półruchów do końca $d$. Przy idealnej grze owce wygrywają ze wszystkich ośmiu startów, a najdłuższa idealna partia ma 44 półruchy.

**Klasy.** W 93,4% pozycji nieterminalnych wygrywa wilk, bo większość pozycji powstaje po błędach owiec. Etykieta „strona na ruchu wygrywa” jest prawie zrównoważona (52,6%), ale zwycięzca już nie.

**Kodowanie dla sieci.** Wektor 65 liczb: 32 bity owiec, 32 bity wilka (one-hot) i bit strony na ruchu. Dla sieci konwolucyjnej ta sama pozycja jako obraz 3×8×8 (owce, wilk, stała płaszczyzna strony).

**Podział danych.** Losowo 80/10/10 (trening, walidacja, test). Zbiór testowy ma 166 518 pozycji, w tym 7 540 wygranych przez owce i 3 725 pozycji decyzyjnych owiec.

**Miary.** Używamy trzech poziomów:

* *dokładność znaku*: czy sieć wskazuje zwycięzcę (także zbalansowana, średnia z obu klas);
* *utrzymanie wygranej* (keep_win): w pozycji wygranej dla strony na ruchu, czy ruch wybrany przez sieć zostawia wygraną; *pozycje decyzyjne* to te na ścieżce idealnej gry owiec, gdzie zły ruch oddaje partię;
* *partie*: 1000 partii owcami (sieć) z idealnym wilkiem, który losuje spośród ruchów optymalnych; liczba przegranych z 95% przedziałem Wilsona.

## 3. Architektura (notebook 01)

Warstwa w pełni połączona liczy $z = Wx + b$; dla binarnego wejścia $Wx$ to suma kolumn $W$ dla zapalonych bitów, czyli „ile neuron lubi owcę lub wilka na danym polu”. Obliczenie ręczne i przez `nn.Linear` dało identyczny wynik.

Sieć wartości `ValueMLP` ma postać 65 → 128 → 64 → 1 z ReLU w warstwach ukrytych i tanh na wyjściu, razem 16 769 parametrów. Tanh pasuje do wartości pozycji w $(-1, 1)$ i jest symetryczna jak sama gra: wartość dla jednej strony to minus wartość dla drugiej. Ruch wybieramy jednym krokiem negamax: $m^* = \arg\max_m(-V(s \oplus m))$.

**Po co nieliniowość.** Porównaliśmy cztery modele na zadaniu „kto wygrywa”:

| model | dokładność | zbalansowana | trafienia w pozycjach owiec |
|---|---|---|---|
| reguła „zawsze wygrywa wilk” | 93,5% | 93,6% | 0,0% |
| regresja logistyczna (scikit-learn) | 93,5% | 93,6% | 0,0% |
| sieć bez aktywacji | 94,0% | 94,0% | 24,5% |
| `ValueMLP` (ReLU) | 96,4% | 96,3% | 57,8% |

Regresja logistyczna nauczyła się w praktyce reguły „zawsze wilk”. Dopiero nieliniowa sieć zaczyna rozpoznawać rzadką klasę, a o grze owcami decydują właśnie te pozycje. W rzucie PCA wejścia pozycje dzielą się głównie według strony na ruchu; w warstwie ukrytej sieci klasy zaczynają się rozdzielać.

## 4. Uczenie (notebook 02)

**Cele.** Cel A to sam znak, $t = v(s)$. Cel B dodaje odległość do końca: $t = v(s)(1 - 0{,}5\,d(s)/44)$, więc szybsza wygrana ma wyższą wartość, a dłuższa obrona mniej ujemną. Cel A wpycha tanh w nasycenie i wiele ruchów dostaje tę samą ocenę.

**Wagi.** Pozycje decyzyjne owiec dostają wagę 30, pozostałe 1 (po normalizacji średnia wag wynosi 1, więc skala straty się nie zmienia).

**Trening.** Strata MSE, Adam, batch 256, early stopping na stracie walidacyjnej. Urządzenie wybraliśmy pomiarem: dla tej sieci epoka na CPU trwała 6,8 s, a na MPS 16,6 s, więc uczyliśmy na CPU.

**Rozrzut gradientu.** Gradient z mini-batcha jest szumem wokół pełnego gradientu: podobieństwo kosinusowe do pełnego gradientu wyniosło 0,39 dla batcha 16, 0,83 dla 256 i 0,99 dla 4096.

| wariant | dokładność znaku | zbalansowana | keep_win owiec (decyzyjne) | przegrane / 1000 partii |
|---|---|---|---|---|
| A bez wag | 97,7% | 83,4% | 74,4% | 1000 |
| B bez wag | 99,5% | 98,0% | 99,3% | 274 |
| A, wagi ×30 | 98,8% | 96,5% | 99,3% | 165 |
| B, wagi ×30 | 99,0% | 97,5% | 99,7% | 78 |

Wariant A bez wag ma wysoką dokładność znaku, a przegrywa wszystkie partie: to najlepsza ilustracja, że dokładność na niezbalansowanych klasach nic nie mówi o grze. Najlepszy wariant (B z wagami) ma na teście $R^2 = 0{,}969$, a w klasie „wygrywają owce” precyzję 89,7%, czułość 95,8% i F1 0,93 (reguła „zawsze wilk”: zera).

## 5. Optymalizacja i regularyzacja (notebook 03)

**Standaryzacja.** Wejścia są bitami, część kolumn jest stała (4 kolumny), więc standaryzacja nic nie daje: strata walidacyjna 0,0607 wobec 0,0556 bez niej.

**Optymalizatory** (6 epok, ta sama sieć):

| optymalizator | strata walidacyjna | keep_win dec |
|---|---|---|
| SGD, η = 0,1 | 0,0826 | 98,0% |
| momentum, η = 0,01 | 0,0769 | 97,7% |
| Adam, η = 0,001 | 0,0556 | 98,8% |

**Czy model jest przeuczony?** Nie. Doszliśmy do tego czterema niezależnymi sprawdzeniami:

1. miary na treningu i teście są prawie równe (dokładność znaku 99,14% wobec 99,00%; keep_win decyzyjne na teście jest nawet wyższe o 0,3 punktu);
2. przy 30 epokach bez zatrzymania strata walidacyjna spadała do przedostatniej epoki;
3. 97,2% pozycji testowych ma dziecko w zbiorze treningowym, więc test jest „blisko” treningu: sieć nie musi uogólniać daleko;
4. kontrola: przy 1% danych przeuczenie pojawia się wyraźnie (strata walidacyjna rośnie po 7. epoce, stosunek straty walidacyjnej do treningowej rzędu setek). Metoda więc działa, a przy pełnych danych nie ma czego wykryć.

**Wybór λ dla L2.** Siatka $\lambda \in \{0, 10^{-6}, 10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}\}$: strata walidacyjna rosła monotonicznie z λ (od 0,0556 do 0,2334). Kandydat λ = 0 został sprawdzony na trzech ziarnach (0,0556, 0,0546, 0,0538) i przyjęty, bo żadne λ > 0 nie poprawiło wyniku o więcej niż rozrzut między ziarnami. Ta sama logika przy 1% danych daje niewielką poprawę minimum straty dla λ = 0,001, czyli L2 pomaga tylko tam, gdzie jest przeuczenie. Dropout 0,1 i 0,2 również pogorszył stratę (0,0623 i 0,0684).

**Ensemble.** Trzy sieci z różnych ziaren mają skorelowane błędy (korelacja 0,69), ale średnia ich ocen i tak obniża MSE z ok. 0,020 do 0,016.

**Wynik końcowy** (test i 1000 partii z idealnym wilkiem):

| model | keep_win dec (test) | przegrane / 1000 | przedział Wilsona |
|---|---|---|---|
| bazowy (model z uczenia, cel B i wagi ×30) | 99,65% | 83 | 6,7% do 10,2% |
| finalny (Adam z harmonogramem kroku) | 99,84% | 28 | 1,9% do 4,0% |
| ensemble trzech finalnych | 99,87% | 4 | 0,16% do 1,0% |

## 6. Konwolucje (notebook 04)

Plansza jako obraz 3×8×8 i sieć `ValueCNN` (24 kanały, kompresja do 4, warstwa ukryta 48) o 18 365 parametrach, czyli podobnie jak `ValueMLP` (16 769). Tu MPS był wyraźnie szybszy: w kolejnych pomiarach od 22,5 do 42 s na epokę wobec ok. 57 do 58,5 s na CPU (czasy różnią się między wykonaniami).

Dwa pomiary pokazują, gdzie założenia konwolucji nie pasują do gry. *Padding* zerami zaniża sygnał przy krawędzi, a wilk stoi przy krawędzi planszy w 35,2% pozycji. *Pooling* 2×2 skleja pola, a 5,2% par pozycji, które pooling utożsamia, ma różnych zwycięzców.

| model | keep_win dec (trening) | keep_win dec (test) | przegrane / 1000 |
|---|---|---|---|
| `ValueCNN`, pierwsza wersja | 99,69% | 99,73% | 73 |
| `ValueMLP` | 99,63% | 99,84% | 28 |

W pierwszej wersji przedziały Wilsona się nie zachodzą, więc różnica w partiach jest istotna. CNN nie była przeuczona (luka trening/test podobna jak w MLP), tylko niedouczona: miała wyższą stratę także na treningu (0,028 wobec 0,015), choć uczyła się dłużej (40 epok do zatrzymania). 
**Douczenie.** Pierwszy trening ciął krok ×0,3 już po jednej epoce bez poprawy, a strata walidacyjna CNN mocno się waha, więc krok malał za wcześnie (sześć cięć w 40 epokach), choć strata treningowa dalej spadała. Ta sama architektura uczona od nowa z cięciem dopiero po 3 epokach bez poprawy (57 epok, najlepsza 49):

| model | strata treningowa | strata walidacyjna | keep_win dec (test) | przegrane / 1000 | przedział Wilsona |
|---|---|---|---|---|---|
| `ValueCNN`, pierwsza wersja | 0,0281 | 0,0399 | 99,73% | 73 | 5,8% do 9,1% |
| `ValueCNN` po douczeniu | 0,0220 | 0,0355 | 99,87% | 7 | 0,3% do 1,4% |
| `ValueMLP` (finalny) | 0,0147 | 0,0299 | 99,84% | 28 | 1,9% do 4,0% |

Przyczyną niedouczenia był harmonogram, nie architektura. Douczona CNN gra lepiej od pojedynczego MLP (przedziały rozłączne), mimo wyższej straty walidacyjnej: strata mierzy średni błąd ocen, a o grze decyduje kolejność ocen w pozycjach decyzyjnych. Z ensemble trzech MLP (4 na 1000) jest nie do odróżnienia na 1000 partiach. Zastrzeżenie: MLP uczyliśmy z cięciem po jednej epoce i nie sprawdzaliśmy, czy łagodniejszy harmonogram poprawiłby i ją.

Z 24 jąder pierwszej warstwy 22 jest aktywnych; wagi środka jądra dla wilka są ujemnie skorelowane z wagami skosów dla owiec (−0,44), czyli jądra uczą się relacji „owca na skos od wilka”.

## 7. Reprezentacje (notebook 05)

**Embedding.** Warstwa ukryta sieci wartości jest reprezentacją pozycji. Z 64-wymiarowego embeddingu wynik da się odczytać liniowo (regresja logistyczna, walidacja krzyżowa) ze zbalansowaną dokładnością 97,6%, z surowych bitów tylko 85,0%. Dwie pierwsze składowe PCA embeddingu wyjaśniają 71% wariancji.

**Autoenkoder** pozycji z wąskim gardłem $k$:

| $k$ | bity poprawnie | pole wilka | pola owiec | cała pozycja |
|---|---|---|---|---|
| 4 | 95,4% | 14,4% | 8,0% | 0,6% |
| 8 | 97,6% | 82,8% | 42,3% | 33,4% |
| 16 | 99,8% | 99,6% | 98,4% | 98,0% |

Kod autoenkodera (k = 16) zachowuje pozycję, ale nie wartość: wynik odczytany z niego liniowo ma zbalansowaną dokładność tylko 74,8%. Autoenkoder uczy się tego, co potrzebne do odtworzenia planszy; kto wygrywa, nie ma dla niego znaczenia.

**Enkoder zamrożony, fine-tuning, od zera** (keep_win decyzyjne na teście):

| wariant | 1% danych | 100% danych |
|---|---|---|
| enkoder zamrożony, uczona tylko głowa | 59,4% | 68,7% |
| fine-tuning całości | 66,9% | 99,5% |
| od zera | 68,7% | 99,6% |

Wstępne uczenie autoenkoderem nie pomogło w żadnym wariancie: przy tak tanich danych (solver daje etykietę każdej pozycji) uczenie od zera wygrywa.

## 8. Procesy Markowa i uczenie ze wzmocnieniem (notebook 06)

**Łańcuch Markowa.** Gdy obie strony grają losowo, gra jest łańcuchem Markowa z dwoma stanami pochłaniającymi. Prawdopodobieństwo wygranej owiec liczymy dokładnie po warstwach grafu gry: średnio 9,62% po ośmiu startach (od 9,1% do 10,1% zależnie od startu). Symulacja 4000 losowych partii dała 409 wygranych owiec (10,2%, przedział Wilsona 9,3% do 11,2%), zgodnie z wartością dokładną.

**Proces decyzyjny Markowa.** Gdy strony wybierają ruchy, równanie Bellmana w postaci negamax, $V(s) = \max_m(-V(s \oplus m))$, liczone po tym samym porządku stanów, odtwarza rozwiązanie gry w 100% stanów.

**TD(λ).** Sieć uczy się wyłącznie z partii, które gra sama ze sobą, i nagrody ±1 na końcu. λ-zwrot w zapisie negamax:

$$G_t^\lambda = \gamma\Bigl[(1 - \lambda)\bigl(-V(s_{t+1})\bigr) + \lambda\bigl(-G_{t+1}^\lambda\bigr)\Bigr], \qquad G_T^\lambda = \pm 1.$$

Dla λ = 0 to cel TD(0), dla λ = 1 wynik partii (Monte Carlo). Ustawienia: γ = 0,98, eksploracja ε od 0,2 do 0,02, ucięcie zwrotu po ruchu eksploracyjnym, bufor 200 tys. pozycji, Adam, 1,5 mln partii na przebieg, ta sama architektura co sieć nadzorowana.

**Wybór λ.** Siatka λ ∈ {0; 0,4; 0,7; 0,9; 1} na trzech ziarnach, 14 z 15 przebiegów: trzeci przebieg λ = 1 dwukrotnie przerwał brak pamięci RAM. Nie zmienia to wyboru, bo dwa gotowe ziarna λ = 1 przegrały 10 i 29 partii. Walidacja: utrzymanie wygranej w pozycjach decyzyjnych na pełnym zbiorze walidacyjnym i 400 partii z idealnym wilkiem (ziarno wilka inne niż w teście). Reguła: najpierw najmniej przegranych partii, przy remisie wyższe keep_win decyzyjne. Kolejność kryteriów ustaliliśmy po obejrzeniu wyników walidacyjnych; test pozostał nietknięty.

| λ | ziarna | keep_win dec (średnia) | przegrane na 400 (kolejne ziarna) |
|---|---|---|---|
| 0 | 3 | 93,7% | 0, 2, 12 |
| 0,4 | 3 | 95,5% | 0, 0, 0 |
| 0,7 | 3 | 96,8% | 0, 0, 1 |
| 0,9 | 3 | 96,7% | 39, 3, 4 |
| 1 | 2 | 96,6% | 10, 29 |

Miara pozycyjna rośnie z λ, ale partie przegrywają głównie λ = 0 oraz λ ≥ 0,9. Wybrane λ = 0,4 (ziarno 0). Na 1000 partiach z nowym ziarnem wilka trzy ziarna λ = 0,4 przegrały 0, 0 i 1 raz.

**Test: self-play kontra uczenie nadzorowane** (zespół trzech sieci z rozdziału 5):

| miara (test) | self-play TD(λ = 0,4) | nadzorowana |
|---|---|---|
| keep_win owiec, pozycje decyzyjne | 94,63% | 99,87% |
| keep_win owiec, wszystkie | 92,28% | 99,83% |
| przegrane / 1000, przeszukiwanie 1 półruch | 0 (0,0% do 0,4%) | 4 (0,2% do 1,0%) |
| przegrane / 1000, 2 półruchy | 0 | 208 |
| przegrane / 1000, 3 półruchy | 0 | 0 |

Sieć RL ocenia losowe pozycje wyraźnie gorzej, a mimo to gra bezbłędnie już bez przeszukiwania. Przyczyną jest rozkład danych: self-play ogląda pozycje na ścieżce sensownej gry (odwiedził 37,6% osiągalnych pozycji), a uczenie nadzorowane wszystkie pozycje po równo, w tym bardzo wiele takich, do których rozsądna partia nie prowadzi.

Przeszukiwanie na 2 półruchy psuje sieć nadzorowaną (208 przegranych). Przy parzystej głębokości liście drzewa to pozycje z owcami na ruchu, które ta sieć ocenia gorzej (zgodność znaku 99,15% wobec 99,75% z wilkiem na ruchu), a negamax chętnie wybiera właśnie przeszacowane liście. Przy 3 półruchach liście znów mają wilka na ruchu i obie sieci nie przegrywają.

**Uogólnianie.** Na 24 startach spoza treningu (wilk na innych polach górnej połowy planszy, owce wygrywają przy idealnej grze), po 100 partii z każdego: sieć RL przegrywa 10 z 2400 partii, sieć nadzorowana 97. Z przeszukiwaniem na 3 półruchy obie 0. Sieć RL odwiedziła w treningu tylko 4 z tych 24 startów, a mimo to radzi sobie lepiej.

**Gracz finalny.** Wybrany na partiach walidacyjnych: sieć RL λ = 0,4 bez przeszukiwania (przy remisie reguła wybiera płytsze, szybsze przeszukiwanie).

## 9. Prezentacja

**Notebook 00 (jedna strona).** Cztery punkty wstępu, jedna tabela z przegranymi na 1000 partii od pierwszej sieci do najlepszej, krótki wniosek liczony z wyników i gra w widgecie (ipywidgets) przeciw graczowi finalnemu. Kod jest zwinięty.

**Aplikacja w przeglądarce.** `Prezentacja.bat` (Windows) albo `Prezentacja.command` (macOS) w głównym katalogu repozytorium uruchamia lokalny serwer i otwiera przeglądarkę. Aplikacja pokazuje grę, animację przepływu aktywacji przez sieć, przewodnik „Jak sieć decyduje”, drzewo ruchów i graf gry. Wagi sieci z PyTorcha przenosi do niej skrypt eksportu; wbudowany test zgodności porównuje wyniki JavaScriptu z Pythonem na 1959 pozycjach (jedyna różnica to wybór między dwoma równorzędnymi, wygrywającymi ruchami). Sieć nadzorowana jest w przeglądarce jedną z trzech sieci zespołu, bo animacja pokazuje pojedynczą sieć.

## 10. Wnioski i ograniczenia

**Wnioski.**

1. Dokładność na niezbalansowanych klasach nie mówi nic o grze. O jakości gracza decydują rzadkie pozycje decyzyjne; widać to zarówno w miarach (keep_win), jak i w partiach.
2. Cel z odległością do końca i wagi pozycji decyzyjnych to największy pojedynczy postęp w uczeniu nadzorowanym (z 1000 do 78 przegranych na 1000).
3. Przy pełnych danych sieć nie jest przeuczona; regularyzacja nie pomaga, pomaga dłuższe uczenie i ensemble.
4. Sieć konwolucyjna po douczeniu gra lepiej od pojedynczego MLP, choć jej założenia (padding, pooling) nie pasują w pełni do małej planszy z ważnymi krawędziami. Harmonogram kroku uczenia okazał się ważniejszy niż wybór architektury.
5. Uczenie wstępne autoenkoderem nie pomaga, gdy etykiety są darmowe.
6. Uczenie ze wzmocnieniem bez solvera gra lepiej od nadzorowanego (0 wobec 4 przegranych na 1000), mimo gorszych ocen losowych pozycji. Gracza trzeba więc wybierać na partiach, bo miary pozycyjne wskazywały gorszego.
7. Głębsze przeszukiwanie nie zawsze pomaga: parzysta głębokość wystawia na liście pozycje, które sieć ocenia słabiej.

**Ograniczenia.** Jedna mała gra z pełnym rozwiązaniem; wnioski o rozkładzie danych mogą zależeć od asymetrii gry. Część konfiguracji ma jeden przebieg. Różnice rzędu pojedynczych partii na tysiąc mieszczą się w szumie (pokazują to przedziały Wilsona). Ocena gry korzysta z solvera jako sędziego, czego w grze bez rozwiązania nie dałoby się zrobić.

## Bibliografia

1. Goodfellow I., Bengio Y., Courville A. (2016). *Deep Learning*. MIT Press.
2. Kingma D. P., Ba J. (2015). Adam: A Method for Stochastic Optimization. *ICLR 2015*.
3. Srivastava N. i in. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. *JMLR*, 15, 1929 do 1958.
4. Sutton R. S., Barto A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
5. Tesauro G. (1995). Temporal Difference Learning and TD-Gammon. *Communications of the ACM*, 38(3), 58 do 68.
6. Silver D. i in. (2017). Mastering the game of Go without human knowledge. *Nature*, 550, 354 do 359.
7. Norris J. R. (1997). *Markov Chains*. Cambridge University Press.
8. Wilson E. B. (1927). Probable Inference, the Law of Succession, and Statistical Inference. *JASA*, 22(158), 209 do 212.
9. Paszke A. i in. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *NeurIPS 2019*.
10. Pedregosa F. i in. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825 do 2830.

## Dodatek: odtwarzanie wyników

```bash
cd Now
uv sync
uv run pytest -q
uv run jupyter lab notebooks/
uv run python scripts/td_runs.py grid --workers 3   # siatka TD(λ), ok. 3 h na 3 rdzeniach
uv run python scripts/td_runs.py final              # wybór λ, test, przeszukiwanie, nowe starty
```

Notebooki 01 do 05 liczą i zapisują swoje wyniki same (od kilku do kilkudziesięciu minut każdy). Notebook 06 czyta wyniki siatki TD(λ) i oceny końcowej.
