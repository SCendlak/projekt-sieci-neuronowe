# Wilk i owce: sieć neuronowa od zera, uczenie nadzorowane i uczenie ze wzmocnieniem

**Autor:** [DO UZUPEŁNIENIA: imię i nazwisko, numer albumu]
**Uczelnia, kierunek:** [DO UZUPEŁNIENIA]
**Przedmiot i prowadzący:** [DO UZUPEŁNIENIA]
**Data:** [DO UZUPEŁNIENIA]

> Szkic wygenerowany skryptem `scripts/make_report.py`. Wszystkie liczby pochodzą z plików JSON w katalogu `data/`, a rysunki z wykonanych notebooków.

## Streszczenie

Zbudowaliśmy od zera, w samym NumPy, bibliotekę sieci neuronowych (warstwy, propagacja wsteczna, funkcje straty, SGD i Adam) i użyliśmy jej do nauczenia sieci gry w wilka i owce. Grę rozwiązaliśmy całkowicie analizą wsteczną (2 013 760 legalnych stanów), co dało idealnego przeciwnika i sędziego do oceny. Porównaliśmy dwa sposoby uczenia sieci wartości: nadzorowane (cele z rozwiązania gry) i ze wzmocnieniem (self-play z TD(λ), bez żadnej wiedzy z rozwiązania). Główny wynik: **uczenie nadzorowane daje lepsze oceny losowych pozycji, a uczenie ze wzmocnieniem lepszą grę**. Sieć nadzorowana utrzymuje wygraną owiec w 99,56% losowych pozycji testowych, ale bez przeszukiwania przegrywa część partii z idealnym wilkiem. Sieć TD(0) ma na tych samych pozycjach tylko 91,5%, a w 10 000 partiach z idealnym wilkiem nie przegrała ani razu (w najlepszym z trzech ziaren; wyniki RL bez przeszukiwania mocno zależą od ziarna, a λ = 0,7 z przeszukiwaniem na 3 półruchy nie przegrało w żadnym z trzech). Przyczyną jest rozkład danych: o wyniku partii decydują rzadkie pozycje na ścieżce poprawnej gry, a self-play ogląda właśnie je. Finalny gracz został wybrany na partiach: sieć RL λ = 0,7 bez przeszukiwania przegrała 2 z 10 000 partii raportowych.

## 1. Wstęp i cel

Wilk i owce to gra dwuosobowa na ciemnych polach szachownicy: cztery owce próbują zamknąć wilka, wilk próbuje przedostać się przez ich linię. Gra jest na tyle mała, że da się ją rozwiązać całkowicie, a na tyle duża (ponad dwa miliony stanów), że zapamiętanie wszystkich pozycji przez sieć nie jest oczywiste. To dobre pole do porównania metod uczenia, bo dla każdej decyzji sieci znamy prawdziwą odpowiedź.

Cele projektu:

1. napisać bibliotekę sieci neuronowych od zera w NumPy, bez PyTorcha, TensorFlow i scikit-learn, i sprawdzić jej poprawność;
2. na małej grze (kółko i krzyżyk) przećwiczyć cały schemat: idealne rozwiązanie, sieć wartości, wybór ruchu, pomiar względem idealnej gry;
3. rozwiązać wilka i owce i nauczyć sieć gry dwoma sposobami, nadzorowanie i przez self-play, a następnie je porównać;
4. udostępnić grę z siecią w Jupyterze (ipywidgets).

Cały kod, testy, notebooki i skrypty odtwarzające wyniki są w repozytorium projektu (opis w `README.md`).

## 2. Podstawy teoretyczne

### 2.1. Neuron, warstwa, sieć

Neuron liczy ważoną sumę wejść i przepuszcza ją przez nieliniową funkcję aktywacji: $z = \mathbf{w}^\top \mathbf{x} + b$, $a = \varphi(z)$. Warstwa gęsta to wiele neuronów naraz; dla paczki $N$ przykładów zapisanych w wierszach macierzy $X$:

$$Z = XW + \mathbf{b}, \qquad A = \varphi(Z).$$

Sieć wielowarstwowa jest złożeniem takich warstw. Używamy trzech aktywacji: ReLU $\max(0, z)$ o pochodnej $\mathbb{1}[z > 0]$, tangensa hiperbolicznego o pochodnej $1 - \tanh^2 z$ i sigmoidy $\sigma(z) = 1/(1 + e^{-z})$ o pochodnej $\sigma(z)(1 - \sigma(z))$.

Wagi startowe losujemy tak, żeby wariancja sygnału nie rosła ani nie malała z warstwy na warstwę: przed ReLU według He i in. (2015), $W_{ij} \sim \mathcal{N}(0, 2/d_{in})$, przed tanh i sigmoidą według Glorota i Bengio (2010), $W_{ij} \sim \mathcal{N}(0, 2/(d_{in} + d_{out}))$.

### 2.2. Propagacja wsteczna

Gradient straty po wagach liczymy regułą łańcuchową od końca sieci. Każda warstwa dostaje $G = \partial L / \partial Y$ i oddaje gradient po swoim wejściu. Dla warstwy gęstej $Y = XW + \mathbf{b}$:

$$\frac{\partial L}{\partial W} = X^\top G, \qquad \frac{\partial L}{\partial \mathbf{b}} = \sum_n G_{n,:}, \qquad \frac{\partial L}{\partial X} = G W^\top,$$

a dla aktywacji $\partial L / \partial Z = G \odot \varphi'(Z)$.

### 2.3. Funkcje straty

Błąd średniokwadratowy $L = \frac{1}{M} \sum_i (\hat{y}_i - y_i)^2$ stosujemy do regresji wartości pozycji, binarną entropię krzyżową $L = -\frac{1}{M} \sum_i [y_i \ln \hat{y}_i + (1 - y_i) \ln (1 - \hat{y}_i)]$ do klasyfikacji (XOR). Przed logarytmem $\hat{y}$ obcinamy do $[\varepsilon, 1 - \varepsilon]$. Obie straty mogą mieć wagi przykładów $w_n$: $L = \frac{1}{M} \sum_i w_{n(i)} \ell_i$; wagi o średniej 1 zachowują skalę straty.

### 2.4. Optymalizacja

SGD z momentum: $v_t = \mu v_{t-1} - \eta g_t$, $\theta_t = \theta_{t-1} + v_t$. Adam (Kingma i Ba, 2015) śledzi średnie kroczące gradientu i jego kwadratu, koryguje ich obciążenie i skaluje krok osobno dla każdej wagi:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \quad \theta_t = \theta_{t-1} - \eta \frac{m_t / (1 - \beta_1^t)}{\sqrt{v_t / (1 - \beta_2^t)} + \varepsilon}.$$

### 2.5. Uczenie nadzorowane a uczenie ze wzmocnieniem

W uczeniu nadzorowanym sieć dostaje pary (wejście, poprawna odpowiedź). W grze oznacza to, że ktoś musi znać wartość każdej pozycji, tu solver. W uczeniu ze wzmocnieniem (Sutton i Barto, 2018) agent sam gra i dostaje tylko nagrodę na końcu partii ($\pm 1$); musi sam ustalić, które ruchy przyczyniły się do wyniku.

Oba podejścia uczą tu tę samą **funkcję wartości** $V(s)$: oczekiwany wynik z perspektywy strony na ruchu. Ruch wybieramy jednym krokiem przeszukiwania: $m^* = \arg\max_m \bigl(-V(s \oplus m)\bigr)$; minus wynika z tego, że po ruchu na ruchu jest przeciwnik (zapis negamax).

### 2.6. TD(λ)

Metoda różnic czasowych TD(0) uczy $V(s_t)$ w stronę oceny następnego stanu, $\gamma(-V(s_{t+1}))$, a metoda Monte Carlo w stronę wyniku całej partii. TD(λ) łączy obie przez λ-zwrot, który w grze dwuosobowej z negamaksem ma postać

$$G_t^\lambda = \gamma \Bigl[(1 - \lambda)\bigl(-V(s_{t+1})\bigr) + \lambda\bigl(-G_{t+1}^\lambda\bigr)\Bigr], \qquad G_T^\lambda = r_T = \pm 1.$$

Dla $\lambda = 0$ to cel TD(0), dla $\lambda = 1$ wynik partii. Używamy wersji offline (forward view): λ-zwroty liczymy po każdej partii, co jest równoważne TD(λ) ze śladami uprawnień, gdy wagi zmienia się dopiero po partii (Sutton i Barto, 2018, rozdz. 12). Po ruchach eksploracyjnych ucinamy zwrot, podobnie jak w Q(λ) Watkinsa (1989): w stanie z ruchem losowym bierzemy ocenę najlepszego ruchu zamiast dalszej części partii.

Pomysł, żeby program uczył się gry przez porównywanie własnych ocen w kolejnych pozycjach, pochodzi od Samuela (1959, warcaby). Tesauro (1995) pokazał w programie TD-Gammon, że sieć z jedną warstwą ukrytą ucząca się TD(λ) wyłącznie przez self-play osiąga w tryktraku poziom mistrzowski. Nasz etap RL to ten sam schemat w mniejszej skali.

## 3. Biblioteka `wilk.nn` i jej weryfikacja

Biblioteka (`src/wilk/nn.py`) ma warstwy `Dense`, `ReLU`, `Tanh`, `Sigmoid` z metodami `forward` i `backward`, straty `MSE` i `BinaryCrossEntropy` z wagami przykładów, optymalizatory `SGD` i `Adam`, model `Sequential` (zapis i odczyt wag oraz architektury w `.npz`), funkcje `fit` (epoki), `fit_steps` (zadana liczba kroków z early stopping) i `gradient_check`. Losowość pochodzi wyłącznie z `numpy.random.default_rng`.

**Test gradientu.** Gradient z propagacji wstecznej porównujemy z gradientem numerycznym z różnicy centralnej, $(L(\theta + \varepsilon e_i) - L(\theta - \varepsilon e_i)) / 2\varepsilon$, dla sieci 3, 5 (tanh), 4 (ReLU), 1 (sigmoida). Największy błąd względny wyniósł 1,3·10^-8 dla BCE i 2,8·10^-8 dla MSE, przy progu $10^{-6}$. Żeby pokazać, że test wykrywa błędy, celowo zepsuliśmy pochodną tanh ($1 - a$ zamiast $1 - a^2$): błąd w pierwszej warstwie wzrósł do 1,00, a w ostatniej (za tanh) został na poziomie 4,2·10^-10, czyli błąd pojawia się dokładnie tam, gdzie powinien.

**XOR.** Sieć 2, 8 (tanh), 1 (sigmoida) ze stratą BCE rozwiązała XOR w 9 epokach z Adamem ($\eta = 0{,}05$) i w 13 z SGD z momentum ($\eta = 0{,}5$, $\mu = 0{,}9$); 500 epok trwało odpowiednio 30 ms i 20 ms.

![Rysunek 1. XOR: spadek straty BCE dla Adama i SGD z momentum.](figures/xor_strata.png)

*Rysunek 1. XOR: spadek straty BCE dla Adama i SGD z momentum.*

![Rysunek 2. XOR: granica decyzyjna sieci 2, 8, 1.](figures/xor_granica.png)

*Rysunek 2. XOR: granica decyzyjna sieci 2, 8, 1.*

Całość jest pokryta testami jednostkowymi (pytest): test gradientu z wagami przykładów i bez, XOR, zapis i odczyt, stabilność sigmoidy i BCE.

## 4. Rozgrzewka: kółko i krzyżyk

Minimax z memoizacją (negamax) rozwiązuje grę w 14 ms: 5 478 osiągalnych stanów, z czego 958 końcowych; wartość pustej planszy to 0 (remis). Stan kodujemy jako 27 wejść (dla każdego pola: moje, przeciwnika, puste) z perspektywy gracza na ruchu, więc jedna sieć gra oboma znakami.

Sieć 27, 64 (ReLU), 32 (ReLU), 1 (tanh) ma 3 905 parametrów i uczy się wartości minimaksu stratą MSE. Przy losowym podziale 80/20 osiąga dokładność wartości 99,8% na treningu i tylko 82,2% na walidacji (strata 0,0083 wobec 0,1603), a mimo to wybiera ruch optymalny w 99,6% stanów. Sieć w dużej mierze zapamiętuje pozycje; przy wyborze ruchu liczy się jednak tylko kolejność ocen. Model uczony na wszystkich stanach (2,9 s) wybiera ruch optymalny w 100,0% stanów (gracz losowy: 58,0%).

| przeciwnik | sieć gra jako | wygrane | remisy | przegrane |
|---|---|---|---|---|
| losowy | X | 995 | 5 | 0 |
| losowy | O | 850 | 150 | 0 |
| minimax | X | 0 | 1000 | 0 |
| minimax | O | 0 | 1000 | 0 |

Przeciw minimaksowi rozgałęzionemu po wszystkich ruchach optymalnych sieć zremisowała wszystkie 247 możliwych partii.

![Rysunek 3. Kółko i krzyżyk: strata treningowa i walidacyjna przy podziale 80/20.](figures/ttt_strata.png)

*Rysunek 3. Kółko i krzyżyk: strata treningowa i walidacyjna przy podziale 80/20.*

![Rysunek 4. Kółko i krzyżyk: oceny ruchów przez sieć (z lewej) i przez minimax (z prawej).](figures/ttt_mapa.png)

*Rysunek 4. Kółko i krzyżyk: oceny ruchów przez sieć (z lewej) i przez minimax (z prawej).*

## 5. Wilk i owce: reguły, reprezentacja i rozwiązanie

**Reguły.** Plansza 8×8, gra tylko na 32 ciemnych polach; wiersz 0 to strona owiec. Cztery owce startują na ciemnych polach wiersza 0, wilk na jednym z czterech ciemnych pól wiersza 7 (domyślnie w rogu). Owca idzie o jedno pole po skosie do przodu, wilk o jedno pole po skosie w dowolną stronę, bez bić. Wilk wygrywa, gdy dojdzie do wiersza 0; strona bez legalnego ruchu przegrywa (owce wygrywają, gdy zamkną wilka). Kto zaczyna, jest parametrem.

**Reprezentacja.** Ciemne pola numerujemy 0 do 31 ($n = 4w + \lfloor k/2 \rfloor$). Stan to 32-bitowa maska owiec, pole wilka i strona na ruchu. Zbiór pól owiec numerujemy w kombinatorycznym systemie liczbowym, $k = \binom{p_0}{1} + \binom{p_1}{2} + \binom{p_2}{3} + \binom{p_3}{4}$, więc każdy stan ma indeks $(\text{wilk} \cdot 35960 + k) \cdot 2 + \text{strona}$, razem 2 301 440 indeksów.

**Gra jest skończona.** Każdy ruch owcy zwiększa sumę numerów wierszy owiec $P$ o 1, ruch wilka jej nie zmienia, a $P \le 28$. Owce muszą ruszać się co drugi półruch, więc partia trwa najwyżej 57 półruchów i nie ma remisów.

**Analiza wsteczna.** Dzieci stanu z owcami na ruchu leżą na poziomie $P + 1$, dzieci stanu z wilkiem na ruchu na tym samym poziomie, ale z owcami na ruchu. Przechodząc poziomy od 28 w dół (w poziomie najpierw owce, potem wilk), zawsze znamy wartości dzieci. Każdy poziom liczymy wektorowo w NumPy. Dla każdego stanu zapisujemy wynik $v = \pm 1$ (z perspektywy strony na ruchu) i liczbę półruchów do końca $d$ (zwycięzca kończy najszybciej, przegrany broni się najdłużej). Całość z osiągalnością trwa 0,34 s. Wynik sprawdziliśmy niezależną, czysto rekurencyjną implementacją po wszystkich stanach osiągalnych (bez rozbieżności), a testy jednostkowe sprawdzają spójność na losowej próbce stanów.

**Statystyki.** Legalnych stanów jest 2 013 760, osiągalnych z któregoś startu 1 788 326, w tym 123 152 końcowych: 115 306 z wilkiem na wierszu 0, 7 472 z zablokowanym wilkiem i 374 z owcami bez ruchu. W 93,4% osiągalnych pozycji nieterminalnych wygrywa wilk: większość pozycji powstaje po błędach owiec. Przy idealnej grze **owce wygrywają z 8 z 8 startów** (cztery pola wilka, każda strona zaczynająca); najdłuższa idealna partia ma 44 półruchy.

![Rysunek 5. Pozycja startowa (przerywane okręgi: inne pola startowe wilka) i numeracja ciemnych pól.](figures/wo_plansza.png)

*Rysunek 5. Pozycja startowa (przerywane okręgi: inne pola startowe wilka) i numeracja ciemnych pól.*

![Rysunek 6. Rozkład liczby półruchów do końca przy idealnej grze, osobno według zwycięzcy.](figures/wo_glebokosc.png)

*Rysunek 6. Rozkład liczby półruchów do końca przy idealnej grze, osobno według zwycięzcy.*

![Rysunek 7. Idealna partia ze startu domyślnego, co czwarty półruch.](figures/wo_idealna_partia.png)

*Rysunek 7. Idealna partia ze startu domyślnego, co czwarty półruch.*

### 5.1. Graf gry i jego policzalność

Pozycje i ruchy tworzą skończony graf skierowany bez cykli. Jeśli warstwą pozycji nazwiemy $2P + s$ ($s = 1$, gdy na ruchu są owce), każdy ruch przenosi grę dokładnie o jedną warstwę w prawo, warstw jest 58, a partia ma najwyżej 57 półruchów. Cały graf da się więc policzyć i narysować (rysunek 8). Wszystkich ustawień czterech owiec i wilka na różnych polach szachownicy, ze stroną na ruchu, jest 76 245 120. Na 32 ciemnych polach zostaje 2 301 440 indeksów, legalnych jest 2 013 760, a osiągalnych z ośmiu startów 1 788 326. Łączą je 6 805 800 przejścia. Różnych partii (ciągów ruchów od startu do końca gry) jest jednak znacznie więcej: programowanie dynamiczne po warstwach ($N(s) = \sum_c N(c)$, koniec gry liczy się jako 1) daje 5,5·10^32 partii ze startu domyślnego i 5,9·10^33 ze wszystkich ośmiu startów, a owce wygrywają tylko w 0,0064% z nich. Gdy owce grają wyłącznie ruchami optymalnymi, a wilk dowolnie, zostaje 5,5·10^17 partii i owce wygrywają wszystkie; gdy owcami gra finalna sieć RL, zostaje 3,7·10^9 partii, a owce wygrywają 8,9% z nich (wilk, który trafi w słabe miejsca sieci, ma przed sobą wiele dalszych partii). Z osiągalnych pozycji sieć nadzorowana uczyła się na 1 332 139 (74,5%), a sieć RL w 1,5 mln partii samouczenia odwiedziła 660 325 (36,9%).

Pozycje dzielimy według tego, co może w nich zepsuć strona na ruchu. **Decyzyjna** to pozycja wygrana, w której co najmniej jeden ruch traci wygraną (130 957 pozycji). **Krytyczna** to decyzyjna z dokładnie jednym ruchem wygrywającym (60 206); tu sieć musi trafić jedyny ruch. Pozostałe to pozycje **pewne** (każdy ruch wygrywa, 745 560), **przegrane** (788 657) i końcowe (123 152). Finalna sieć RL bez przeszukiwania gra poprawnie w 94,7% pozycji decyzyjnych i w 92,2% krytycznych.

![Rysunek 8. Policzalność gry: od wszystkich ustawień pionków do pozycji widzianych przez sieci (skala logarytmiczna).](figures/graf_policzalnosc.png)

*Rysunek 8. Policzalność gry: od wszystkich ustawień pionków do pozycji widzianych przez sieci (skala logarytmiczna).*

Przegląd (rysunek 9) skleja pozycje warstwy w 154 kubełków według wyniku przy idealnej grze, a przejścia w 204 wstęgi. Pas wygranych owiec jest wąski: większość pozycji powstaje po błędach owiec. Najdłuższa idealna partia (44 półruchy) kończy się zamknięciem wilka przy $P = 22$.

![Rysunek 9. Przegląd grafu gry: warstwy według sumy wierszy owiec P, kubełki według wyniku, najdłuższa idealna partia.](figures/graf_przeglad.png)

*Rysunek 9. Przegląd grafu gry: warstwy według sumy wierszy owiec P, kubełki według wyniku, najdłuższa idealna partia.*

Do wygranej owcom wystarcza jednak mały fragment grafu. Jeśli owce grają jeden ustalony ruch optymalny, a wilk wszystkimi ruchami, ze startu domyślnego powstaje graf 1 523 pozycji i 2 085 przejść, a z ośmiu startów 3 036 pozycji (rysunek 10). Każda jego ścieżka kończy się wygraną owiec; jest w nim 1 524 pozycji decyzyjnych, w tym 262 krytycznych. Wszystkie trzy poziomy grafu można oglądać w aplikacji prezentacyjnej (widok „Graf gry”, `scripts/export_graph.py`).

![Rysunek 10. Strategia idealnych owiec ze startu domyślnego: owce jeden ruch optymalny, wilk wszystkie ruchy.](figures/graf_strategia.png)

*Rysunek 10. Strategia idealnych owiec ze startu domyślnego: owce jeden ruch optymalny, wilk wszystkie ruchy.*

## 6. Uczenie nadzorowane

**Dane i kodowanie.** Zbiór to 1 665 174 osiągalnych stanów nieterminalnych, podzielonych losowo 80/10/10 na trening (1 332 139), walidację i test. Sieć dostaje 65 wejść: 32 bity owiec, 32 bity wilka (one-hot) i bit strony na ruchu. Architektura: 65, 128 (ReLU), 64 (ReLU), 1 (tanh), 16 769 parametrów, MSE, Adam, 150 000 kroków (paczki po 256) z early stopping na walidacji.

**Cele.** A: sam wynik, $t = v$. B: wynik i odległość do końca, $t = v(1 - 0{,}5\, d / 44)$, dzięki czemu zwycięzca woli szybszą wygraną, a przegrany dłuższą obronę.

**Miary.** Ogólna dokładność jest myląca, bo sieć mówiąca zawsze „wygrywa wilk” miałaby jej ponad 90%. Mierzymy więc osobno dla stron i zwycięzców, a jako miarę główną **utrzymanie wygranej**: w pozycjach wygranych dla strony na ruchu odsetek, w których ruch sieci zachowuje wygraną.

**Wagi przykładów.** Porównaliśmy trzy tryby: bez wag, wagi wyrównujące klasy „wygrywa wilk” i „wygrywają owce”, oraz wagi pozycji decyzyjnych (`path`), opisane niżej.

| wariant | znak: wygr. wilk | znak: wygr. owce | znak zbalans. | utrzym. wilk | utrzym. owce | owce, pozycje decyzyjne |
|---|---|---|---|---|---|---|
| A_none | 99,8% | 67,2% | 83,5% | 99,98% | 71,47% | 68,54% |
| A_bal | 98,5% | 99,3% | 98,9% | 99,92% | 97,33% | 96,91% |
| A_path | 99,3% | 96,2% | 97,8% | 99,95% | 99,24% | 99,49% |
| B_none | 99,8% | 95,7% | 97,8% | 99,99% | 99,38% | 99,19% |
| B_bal | 98,9% | 99,5% | 99,2% | 99,95% | 98,13% | 97,80% |
| B_path | 99,6% | 96,2% | 97,9% | 99,93% | 99,56% | 99,52% |
| losowy | 50% | 50% | 50% | 96,49% | 45,36% | 52,42% |

Cel A bez wag rozpoznaje wygraną owiec tylko w 67,2% pozycji i utrzymuje ją w 71,5%: sieć nauczyła się głównie, że zwykle wygrywa wilk. Na miarach pozycyjnych cel B jest lepszy od A w każdym trybie wag; w partiach (tabela niżej) nie zawsze.

**Znalezisko: rozkład danych to nie rozkład pozycji w grze.** Model B bez wag utrzymywał wygraną owiec w 99,38% pozycji testowych, a mimo to przeciw idealnemu losowemu wilkowi wygrał tylko 585 z 1000 partii. Rozbiór partii (gra kończona na pierwszym błędzie owiec) pokazał, że z 1000 partii 400 przegranych pochodziło z zaledwie 3 pozycji, a 395 z jednej (owce wygrywają w niej w 3 półruchach). Idealny wilk, broniąc się najdłużej, prowadzi grę właśnie do takich pozycji, a losowa próbka stanów prawie ich nie zawiera.

Dlatego dodaliśmy wagi `path`: przechodzimy grę od wszystkich startów, owce wykonują tylko ruchy zachowujące wygraną, wilk wszystkie; pozycje owiec na tej ścieżce i ich dzieci (między nimi sieć wybiera ruch) dostają wagę 10. Takich pozycji jest 143 730, w treningu 113 286. Model B_path wygrał 969 z 1000 partii.

| wariant | owce vs deterministyczny wilk | owce vs idealny losowy wilk |
|---|---|---|
| A_none | 0/8 | 0/1000 |
| A_bal | 1/8 | 520/1000 |
| A_path | 8/8 | 950/1000 |
| B_none | 8/8 | 585/1000 |
| B_bal | 0/8 | 333/1000 |
| B_path | 8/8 | 969/1000 |

![Rysunek 11. Uczenie nadzorowane: strata walidacyjna dla celów A i B oraz trzech trybów wag.](figures/nadz_trening.png)

*Rysunek 11. Uczenie nadzorowane: strata walidacyjna dla celów A i B oraz trzech trybów wag.*

**Uogólnianie.** Przy tym samym budżecie kroków i early stopping trenowaliśmy na coraz większej części stanów:

| część stanów | stany | utrzym. owce (test) | owce vs idealny wilk |
|---|---|---|---|
| 0,1% | 1 665 | 65,3% | 0/1000 |
| 1% | 16 652 | 79,8% | 0/1000 |
| 5% | 83 259 | 90,0% | 87/1000 |
| 20% | 333 035 | 97,5% | 755/1000 |
| 80% | 1 332 139 | 99,6% | 971/1000 |

Miara pozycyjna rośnie płynnie, a wynik partii skokowo, bo partia wymaga kilkudziesięciu poprawnych decyzji z rzędu. Podobnie jak w kółku i krzyżyku sieć uczy się w dużej mierze konkretnych pozycji. Rozmiar sieci przy 80% danych:

| warstwy ukryte | parametry | utrzym. owce | owce vs idealny wilk |
|---|---|---|---|
| 32, 16 | 2 657 | 97,02% | 648/1000 |
| 64, 32 | 6 337 | 98,71% | 988/1000 |
| 128, 64 | 16 769 | 99,56% | 974/1000 |

![Rysunek 12. Uogólnianie: utrzymanie wygranej na teście i wygrane owiec w partiach w zależności od ilości danych.](figures/nadz_uogolnianie.png)

*Rysunek 12. Uogólnianie: utrzymanie wygranej na teście i wygrane owiec w partiach w zależności od ilości danych.*

![Rysunek 13. Przykłady błędnych ruchów sieci nadzorowanej (strzałka) w testowych pozycjach owiec.](figures/nadz_bledy.png)

*Rysunek 13. Przykłady błędnych ruchów sieci nadzorowanej (strzałka) w testowych pozycjach owiec.*

## 7. Sieć z przeszukiwaniem

**Dostrojenie.** Sprawdziliśmy wagę ×30 i dotrenowanie B_path z krokiem $10^{-4}$. Zgodnie z regułą ustaloną z góry model wybieraliśmy na walidacji (utrzymanie wygranej owiec):

| wariant | walidacja: owce | test: owce | owce vs det. | owce vs idealny |
|---|---|---|---|---|
| B_path | 99,56% | 99,56% | 8/8 | 969/1000 |
| B_path30 | 99,66% | 99,54% | 8/8 | 991/1000 |
| B_path_ft | 99,77% | 99,60% | 4/8 | 917/1000 |

Reguła wskazała B_path_ft, który ma najlepsze miary pozycyjne, ale gra gorzej niż pozostałe warianty. To drugi raz, gdy miara pozycyjna wskazała gorszego gracza.

**Przeszukiwanie.** Zamiast jednego kroku sprawdzamy wszystkie warianty na $d$ półruchów (negamax) i dopiero liście oceniamy siecią; stany końcowe oceniamy regułami, z premią za bliskość wygranej. Drzewo budujemy wektorowo poziomami, a wszystkie liście oceniamy jedną paczką sieci.

| model | d | utrzym. owce (test) | owce vs det. | owce vs idealny | czas ruchu [ms] |
|---|---|---|---|---|---|
| B_path_ft | 1 | 99,60% | 4/8 | 917/1000 | 0,14 |
| B_path_ft | 2 | 99,02% | 8/8 | 638/1000 | 0,26 |
| B_path_ft | 3 | 99,88% | 8/8 | 1000/1000 | 0,38 |
| B_path_ft | 4 | 99,69% | 8/8 | 964/1000 | 0,57 |
| B_path_ft | 6 | 99,91% | 8/8 | 948/1000 | 2,11 |
| B_none | 1 | 99,38% | 8/8 | 585/1000 | 0,14 |
| B_none | 2 | 99,59% | 8/8 | 953/1000 | 0,24 |
| B_none | 3 | 99,64% | 8/8 | 999/1000 | 0,37 |
| B_none | 4 | 99,81% | 8/8 | 998/1000 | 0,55 |
| B_none | 6 | 99,89% | 8/8 | 1000/1000 | 2,12 |

Przeszukiwanie kompensuje słabszą sieć: B_none przechodzi od 585 do 999 wygranych na 1000 przy $d = 3$. Model B_path_ft przy $d = 3$ wygrał 1000 z 1000 partii przy czasie ruchu 0,38 ms. Zależność od $d$ nie jest monotoniczna ($d = 2$: 638), co wyjaśnia parzystość liści: przy nieparzystym $d$ liście drzewa (dla korzenia z owcami na ruchu) mają wilka na ruchu, przy parzystym owce. Sprawdziliśmy to bezpośrednio (`scripts/parity.py`) na 3 388 pozycjach owiec z partii: sieć ocenia liście z owcami na ruchu wyraźnie gorzej (dokładność znaku 97,76% wobec 99,17% dla liści z wilkiem na ruchu), a utrzymanie wygranej owiec na tych pozycjach układa się według parzystości: $d = 1$: 99,91%, $d = 2$: 98,76%, $d = 3$: 99,97%, $d = 4$: 99,73%. Hipoteza parzystości się potwierdza; to korelacja, a nie dowód przyczynowy, ale spójna z wynikami partii. Błędy przy większym $d$ dotyczą pozycji ze środka gry, w których skutki złego ruchu leżą kilkanaście półruchów za horyzontem.

Weryfikacja na większej liczbie partii (95% przedziały Wilsona (1927) dla odsetka przegranych):

| model | d | przegrane owiec | przedział 95% |
|---|---|---|---|
| B_path_ft | 3 | 0/10 000 | od 0,000% do 0,038% |
| B_path30 | 3 | 1/10 000 | od 0,002% do 0,057% |
| B_none | 3 | 6/10 000 | od 0,028% do 0,131% |
| B_none | 6 | 2/10 000 | od 0,005% do 0,073% |

**Idealny wilk nie jest górną granicą przeciw omylnym owcom.** Owce, które z prawdopodobieństwem 0,05 robią losowy ruch, przegrywają z idealnym losowym wilkiem w 46,7% partii, a z niektórymi sieciami częściej, np. z B_none przy $d = 3$ w 51,1% (tabela w rozdziale 9). Idealny gracz w przegranej pozycji wybiera najdłuższą obronę, co jest optymalne przeciw bezbłędnemu przeciwnikowi, ale nie przeciw takiemu, który się myli.

![Rysunek 14. Sieć z przeszukiwaniem: wygrane owiec z idealnym wilkiem i czas ruchu w zależności od głębokości.](figures/przeszukiwanie.png)

*Rysunek 14. Sieć z przeszukiwaniem: wygrane owiec z idealnym wilkiem i czas ruchu w zależności od głębokości.*

## 8. Uczenie ze wzmocnieniem: self-play i TD(λ)

**Zasada.** W tym etapie solver służy wyłącznie jako sędzia przy ocenie. Nie wybiera ruchów, nie daje celów ani wag; kod treningu go nie importuje. Sieć (ta sama architektura i kodowanie, inicjalizacja losowa) gra sama ze sobą obiema stronami i uczy się tylko z wyników tych partii.

**Trening.** Partie toczą się po 256 naraz, wektorowo. Eksploracja ε-zachłanna (ε od 0,2 do 0,02 liniowo), losowa kolumna wilka i strona zaczynająca, $\gamma = 0{,}98$. Pary (stan, λ-zwrot) trafiają do bufora powtórek z 200 tys. ostatnich stanów, po każdej paczce partii 64 kroki Adama. Porównaliśmy $\lambda \in \{0;\ 0{,}7;\ 1\}$ z ucinaniem po ruchach eksploracyjnych oraz $\lambda = 0{,}7$ bez ucinania, każdy po 1 500 000 partii (ok. 20 min na jednym rdzeniu).

![Rysunek 15. Krzywe uczenia TD(λ) przez self-play.](figures/rl_krzywe.png)

*Rysunek 15. Krzywe uczenia TD(λ) przez self-play.*

Wszystkie przebiegi uczą się szybko: już po 100 do 200 tys. partii sieć bez przeszukiwania wygrywa owcami prawie wszystkie partie z idealnym wilkiem. Utrzymanie wygranej na losowych pozycjach testowych zatrzymuje się jednak na poziomie od 90 do 95%.

| przebieg | walidacja: owce | test: owce | test: wilk | owce vs det. | owce vs idealny | pokrycie poz. decyzyjnych |
|---|---|---|---|---|---|---|
| λ = 0 | 91,4% | 91,5% | 99,83% | 8/8 | 1000/1000 | 59,7% |
| λ = 0,7 | 93,1% | 93,0% | 99,76% | 8/8 | 1000/1000 | 62,7% |
| λ = 1 | 94,9% | 94,5% | 99,82% | 5/8 | 923/1000 | 69,1% |
| λ = 0,7 bez ucinania | 90,2% | 90,3% | 99,87% | 8/8 | 976/1000 | 47,7% |

Reguła wyboru na walidacji wskazała λ = 1, który w partiach jest najsłabszy. Weryfikacja na większej liczbie partii z idealnym losowym wilkiem:

| przebieg | przegrane owiec, d = 1 | przedział 95% | owce vs idealny, d = 3 |
|---|---|---|---|
| λ = 0 | 0/10 000 | od 0,000% do 0,038% | 1000/1000 |
| λ = 0,7 | 2/10 000 | od 0,005% do 0,073% | 1000/1000 |
| λ = 1 | 681/10 000 | od 6,333% do 7,321% | 1000/1000 |

Sieć TD(0) z pierwszego przebiegu bez żadnego przeszukiwania nie przegrała żadnej z 10 000 partii z idealnym wilkiem. **Rozrzut między ziarnami jest jednak duży.** Dla λ = 0 i λ = 0,7 dołożyliśmy po dwa przebiegi z innymi ziarnami (`scripts/seeds_td.py`, przegrane owiec na 10 000 partiach z nowym ziarnem):

| λ | ziarno | test: owce | przegrane, d = 1 | przegrane, d = 3 |
|---|---|---|---|---|
| λ = 0 | 0 | 91,5% | 0/10 000 | 0/10 000 |
| λ = 0 | 1 | 90,7% | 451/10 000 | 591/10 000 |
| λ = 0 | 2 | 91,7% | 8/10 000 | 0/10 000 |
| λ = 0,7 | 0 | 93,0% | 2/10 000 | 0/10 000 |
| λ = 0,7 | 1 | 93,4% | 51/10 000 | 0/10 000 |
| λ = 0,7 | 2 | 93,7% | 0/10 000 | 0/10 000 |

Dla λ = 0 przegrane przy $d = 1$ wahają się od 0 do 451, a przy $d = 3$ od 0 do 591: wynik pierwszego przebiegu był szczęściem jednego ziarna. Dla λ = 0,7 jest od 0 do 51 przy $d = 1$ i od 0 do 0 przy $d = 3$. **λ = 0,7 jest więc wyraźnie stabilniejsze niż λ = 0**, a połączenie λ = 0,7 z przeszukiwaniem na 3 półruchy okazało się najbardziej odporne na los. Cel Monte Carlo ($\lambda = 1$) ma największą wariancję (każdy błąd sieci zmienia cel wszystkich wcześniejszych pozycji partii) i gra najgorzej, choć ma najlepsze miary pozycyjne i najwyższe pokrycie pozycji decyzyjnych. Wariant bez ucinania ma najgorsze miary owiec, ale jako wilk najlepiej wykorzystuje błędy omylnych owiec (wygrywa z owcami z ε = 0,05 w 54,2% partii), bo uczył się wartości gry przeciw przeciwnikowi, który czasem gra losowo.

![Rysunek 16. Sieć RL (owce) przeciw idealnemu deterministycznemu wilkowi.](figures/rl_partia.png)

*Rysunek 16. Sieć RL (owce) przeciw idealnemu deterministycznemu wilkowi.*

## 9. Porównanie i wybór finalnego gracza

| gracz | d | test: owce | test: wilk | owce vs det. | owce vs idealny | wilk vs owce z ε = 0,05 / 0,1 / 0,3 | czas treningu |
|---|---|---|---|---|---|---|---|
| losowy | 1 | 45,4% | 96,5% | 0/8 | 0/1000 | 10,4% / 20,9% / 51,6% | brak |
| nadzorowany B_none | 1 | 99,4% | 100,0% | 8/8 | 585/1000 | 46,4% / 69,9% / 97,4% | 90 s |
| nadzorowany B_none | 3 | 99,6% | 100,0% | 8/8 | 999/1000 | 51,1% / 74,6% / 99,0% | 90 s |
| nadzorowany B_path_ft (wybrany na walidacji) | 1 | 99,6% | 99,9% | 4/8 | 917/1000 | 43,0% / 67,1% / 97,3% | 121 s |
| nadzorowany B_path_ft (wybrany na walidacji) | 3 | 99,9% | 100,0% | 8/8 | 1000/1000 | 47,8% / 74,4% / 98,7% | 121 s |
| RL λ = 1 | 1 | 94,5% | 99,8% | 5/8 | 923/1000 | 45,5% / 70,6% / 96,7% | 1184 s |
| RL λ = 1 | 3 | 98,1% | 100,0% | 8/8 | 1000/1000 | 45,7% / 72,0% / 98,7% | 1184 s |

Uczenie nadzorowane wygrywa miary pozycyjne, bo zna wartość każdej pozycji, także tych po błędach owiec. Uczenie ze wzmocnieniem wygrywa partie, bo uczy się na pozycjach, które powstają w rozsądnej grze obu stron; w uczeniu nadzorowanym ten sam efekt trzeba było wymusić wagami `path`. Kosztem RL jest czas: ok. 20 min i 57 156 690 stanów z self-play wobec ok. 2 min i 1 332 139 stanów z solvera, przy czym uczenie nadzorowane wymaga pełnego rozwiązania gry, a RL tylko reguł.

**Zmiana protokołu wyboru.** Trzy razy (rozdziały 6, 7 i 8) miara pozycyjna na walidacji wskazała gorszego gracza. Wcześniejsze wybory zostawiamy w tabelach bez zmian, ale dla gracza w widgecie przyjęliśmy nowy protokół: wybór na partiach z ziarnem A (10 000 partii owiec z idealnym losowym wilkiem dla każdego kandydata; przy remisie mniejsze $d$, potem wynik wilka przeciw owcom z ε = 0,05), a raport na świeżych partiach z ziarnem B.

Wybór (ziarno A):

| kandydat | d | przegrane owiec | wilk vs ε = 0,05 |
|---|---|---|---|
| B_none | 1 | 4047/10 000 | 452/1000 |
| B_none | 3 | 10/10 000 | 514/1000 |
| B_path30 | 1 | 92/10 000 | 443/1000 |
| B_path30 | 3 | 0/10 000 | 506/1000 |
| B_path_ft | 1 | 963/10 000 | 439/1000 |
| B_path_ft | 3 | 0/10 000 | 499/1000 |
| RL λ = 0 | 1 | 0/10 000 | 447/1000 |
| RL λ = 0 | 3 | 0/10 000 | 477/1000 |
| RL λ = 0,7 | 1 | 0/10 000 | 463/1000 |
| RL λ = 0,7 | 3 | 0/10 000 | 473/1000 |
| RL λ = 1 | 1 | 749/10 000 | 458/1000 |
| RL λ = 1 | 3 | 24/10 000 | 467/1000 |

Raport (ziarno B):

| rola | gracz | przegrane owiec | przedział 95% | owce vs det. | wilk vs ε = 0,05 / 0,1 / 0,3 |
|---|---|---|---|---|---|
| zwycięzca | RL λ = 0,7, d = 1 | 2/10 000 | od 0,005% do 0,073% | 8/8 | 47,3% / 71,0% / 97,9% |
| najlepszy nadzorowany | B_path30, d = 3 | 1/10 000 | od 0,002% do 0,057% | 8/8 | 52,5% / 75,1% / 99,3% |
| najlepszy RL | RL λ = 0,7, d = 1 | 2/10 000 | od 0,005% do 0,073% | 8/8 | 47,3% / 71,0% / 97,9% |

Finalnym graczem jest **RL λ = 0,7 z $d = 1$**: sieć nauczona wyłącznie przez self-play, bez przeszukiwania.

**Po jakich rozwiązaniach porusza się finalna sieć.** Graf z rozdziału 5.1 pozwala sprawdzić strategię sieci w całości, a nie tylko na próbce partii. Gdy sieć gra za owce, a wilk wszystkimi legalnymi ruchami, ze startu domyślnego powstaje 2 994 pozycji, zanim sieć straci wygraną (bez ucinania 16 728). Ze strategią idealną ma 726 pozycji wspólnych. Z 1 780 ruchów sieci 1 020 to ruch idealny, 753 to inny ruch, który nadal wygrywa (zwykle wolniej), a **7 traci wygraną** (rysunek 17). Z ośmiu startów takich ruchów jest 8. Istnieje więc wilk, który ogrywa finalną sieć; w partiach z idealnym losowym wilkiem zdarza się to rzadko, bo musi on trafić właśnie w te kilka pozycji. Gdy sieć gra za wilka przeciw owcom grającym wszystkimi ruchami optymalnymi, graf ma 4 668 pozycji zamiast 26 290, a sieć wybiera najdłuższą obronę w 96,0% decyzji.

![Rysunek 17. Strategia sieci RL za owce przeciw każdemu wilkowi na tle strategii idealnej (start domyślny).](figures/graf_strategia_sieci.png)

*Rysunek 17. Strategia sieci RL za owce przeciw każdemu wilkowi na tle strategii idealnej (start domyślny).*

### 9.1. Uogólnianie poza rozkład treningowy

Wszystkie wcześniejsze partie zaczynały się od ośmiu standardowych startów, na których trenowała sieć RL. Żeby sprawdzić, czy sieć nauczyła się gry, a nie tylko zapamiętała pozycje, podzieliliśmy pozycje wygrane dla strony na ruchu na trzy grupy, osobno dla każdej sieci: A to pozycje widziane w treningu tej sieci, B to pozycje osiągalne ze startów, ale niewidziane w treningu, a C to pozycje nieosiągalne z żadnego standardowego startu (225 434 legalnych pozycji). Pozycji z grupy C nie widziała żadna sieć, bo i self-play, i zbiór z solvera obejmowały tylko pozycje osiągalne. Z każdej grupy losujemy do 20 000 pozycji i mierzymy utrzymanie wygranej (kolumna „krytyczne”: tylko pozycje owiec z dokładnie jednym ruchem wygrywającym).

| sieć | grupa | d | owce | owce, krytyczne | wilk |
|---|---|---|---|---|---|
| RL | A: widziane w treningu | 1 | 96,7% | 90,3% | 99,8% |
| RL | A: widziane w treningu | 3 | 99,0% | 97,7% | 99,9% |
| RL | B: osiągalne, niewidziane | 1 | 90,7% | 86,0% | 99,8% |
| RL | B: osiągalne, niewidziane | 3 | 96,8% | 95,3% | 100,0% |
| RL | C: nieosiągalne ze startów | 1 | 95,3% | 77,4% | 99,1% |
| RL | C: nieosiągalne ze startów | 3 | 98,3% | 93,2% | 99,9% |
| nadzorowana | A: widziane w treningu | 1 | 99,7% | 99,5% | 99,9% |
| nadzorowana | A: widziane w treningu | 3 | 99,8% | 99,5% | 100,0% |
| nadzorowana | B: osiągalne, niewidziane | 1 | 99,6% | 99,0% | 99,9% |
| nadzorowana | B: osiągalne, niewidziane | 3 | 99,8% | 99,7% | 100,0% |
| nadzorowana | C: nieosiągalne ze startów | 1 | 99,1% | 94,5% | 99,8% |
| nadzorowana | C: nieosiągalne ze startów | 3 | 99,7% | 98,4% | 99,9% |

Partie owiec przeciw idealnemu losowemu wilkowi, rozpoczęte od losowych pozycji wygranych dla owiec:

| owce | pozycje startowe | przegrane owiec | przedział 95% |
|---|---|---|---|
| sieć RL, d = 1 | C: nieosiągalne | 73/1 000 | 5,8% do 9,1% |
| sieć RL, d = 1 | B: niewidziane przez RL | 168/1 000 | 14,6% do 19,2% |
| sieć RL, d = 3 | C: nieosiągalne | 33/1 000 | 2,4% do 4,6% |
| sieć RL, d = 3 | B: niewidziane przez RL | 58/1 000 | 4,5% do 7,4% |
| sieć nadzorowana, d = 3 | C: nieosiągalne | 5/1 000 | 0,2% do 1,2% |
| sieć nadzorowana, d = 3 | B: niewidziane przez RL | 6/1 000 | 0,3% do 1,3% |

Dla porównania: ze standardowych startów finalna sieć RL przegrywa owcami 2 na 10 000 partii. Najbardziej obrazowy test to starty z owcami na swoim miejscu i wilkiem postawionym gdziekolwiek na wierszach 5 do 8. Każda taka pozycja jest wygrana dla owiec, ale większość z nich jest nieosiągalna ze standardowych startów. Z 24 niestandardowych startów sieć RL bez przeszukiwania przegrywa w 18, łącznie 561 z 4 800 partii; najgorszy jest start z wilkiem na e5, gdy zaczynają owce (200 z 200 przegranych). Sieć nadzorowana z przeszukiwaniem na 3 półruchy przegrywa z tych samych startów 1 partię.

**Wniosek.** Sieć RL wyraźnie gubi się poza rozkładem, na którym trenowała: najbardziej w pozycjach krytycznych i w partiach od nowych startów. Sieć nadzorowana, uczona także na pozycjach po błędach (czyli na szerszym rozkładzie), uogólnia znacznie lepiej, a przeszukiwanie na 3 półruchy częściowo kompensuje błędy obu sieci. To druga strona wniosku z rozdziału 8: self-play skupia dane na pozycjach z rozsądnej gry, co daje świetną grę od standardowych startów, ale słabsze uogólnianie na pozycje, do których rozsądna gra nie prowadzi. W aplikacji prezentacyjnej te pozycje można ustawić w edytorze pozycji („Własna pozycja”).

## 10. Wnioski, ograniczenia i możliwe rozszerzenia

**Wnioski.**

1. Biblioteka napisana od zera w NumPy działa poprawnie (test gradientu, XOR, testy jednostkowe) i wystarcza do uczenia sieci z milionami przykładów.
2. Uczenie nadzorowane daje lepsze oceny losowych pozycji, uczenie ze wzmocnieniem lepszą grę. O jakości gracza decyduje rozkład danych: rzadkie pozycje na ścieżce poprawnej gry są ważniejsze niż średnia po wszystkich stanach.
3. Miary pozycyjne na walidacji nie przewidują wyniku partii; gracza trzeba wybierać na partiach.
4. Płytkie przeszukiwanie ($d = 3$) wyrównuje różnice między modelami: każdy testowany model wygrywa z nim owcami prawie wszystkie partie z idealnym wilkiem.
5. Idealny gracz nie jest najlepszym przeciwnikiem dla omylnego rywala; sieci lepiej wykorzystują błędy owiec.
6. Wyniki RL bez przeszukiwania mocno zależą od ziarna; λ = 0,7 jest stabilniejsze niż λ = 0. Jeden przebieg na konfigurację nie wystarcza do wniosków o różnicach rzędu pojedynczych partii na tysiące.
7. Sieć RL uogólnia słabiej niż nadzorowana: od nowych pozycji startowych, których nie było w treningu, przegrywa wielokrotnie częściej niż od standardowych startów.

**Ograniczenia.** Wyniki dotyczą jednej, małej gry z pełnym rozwiązaniem; wnioski o rozkładzie danych mogą zależeć od tego, jak bardzo asymetryczna jest gra. Większość konfiguracji ma jeden przebieg (dla RL λ = 0 i 0,7 po trzy ziarna, które pokazały duży rozrzut). Hiperparametry (krok uczenia, rozmiar bufora, mnożnik wag `path`) nie były strojone systematycznie. Część różnic w partiach (rzędu pojedynczych partii na tysiąc) mieści się w szumie, co pokazują przedziały ufności. Wybór finalnego gracza na partiach z idealnym wilkiem korzysta z solvera jako sędziego, czego w grze bez rozwiązania nie da się zrobić.

**Możliwe rozszerzenia.** RL zainicjalizowany siecią nadzorowaną (dostrojenie self-playem); gra n×n (np. kółko i krzyżyk na większej planszy) z warstwą konwolucyjną w bibliotece; głębsze przeszukiwanie z alfa-betą i sieć jako funkcja oceny; uczenie polityki zamiast funkcji wartości.

## Bibliografia

1. Samuel A. L. (1959). Some Studies in Machine Learning Using the Game of Checkers. *IBM Journal of Research and Development*, 3(3), 210 do 229.
2. Tesauro G. (1995). Temporal Difference Learning and TD-Gammon. *Communications of the ACM*, 38(3), 58 do 68.
3. Sutton R. S., Barto A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
4. Watkins C. J. C. H. (1989). *Learning from Delayed Rewards*. PhD thesis, University of Cambridge.
5. Kingma D. P., Ba J. (2015). Adam: A Method for Stochastic Optimization. *ICLR 2015*.
6. Glorot X., Bengio Y. (2010). Understanding the difficulty of training deep feedforward neural networks. *AISTATS 2010*.
7. He K., Zhang X., Ren S., Sun J. (2015). Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification. *ICCV 2015*.
8. Wilson E. B. (1927). Probable Inference, the Law of Succession, and Statistical Inference. *Journal of the American Statistical Association*, 22(158), 209 do 212.

## Dodatek: odtwarzanie wyników

Aplikacja prezentacyjna (`presentation/`, uruchamiana `scripts/present.sh`) pokazuje grę z siecią i animację przepływu aktywacji w three.js; sieć i reguły są tam przepisane do JavaScriptu, a zgodność z Pythonem sprawdza test na ok. 2000 pozycjach. Wszystkie wyniki odtwarza `scripts/reproduce.sh` (ok. 70 min na czterech rdzeniach, tryb `--quick` kilka minut), a ten szkic `scripts/make_report.py`. Szczegóły w `README.md`.
