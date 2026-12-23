# Słownik pojęć

Pojęcia używane w projekcie, w kolejności alfabetycznej w czterech grupach: gra, sieci neuronowe, uczenie ze wzmocnieniem, miary i statystyka. Przy angielskich terminach, które występują w kodzie, podany jest odpowiednik.

## Gra i jej rozwiązanie

**Analiza wsteczna** (retrograde analysis): sposób rozwiązania gry od końca. Najpierw oznaczamy pozycje końcowe jako wygrane lub przegrane, potem cofamy się o ruch: pozycja jest wygrana, gdy istnieje ruch do pozycji przegranej dla przeciwnika, a przegrana, gdy każdy ruch prowadzi do pozycji wygranej dla przeciwnika. Powtarzamy, aż nic się nie zmienia.

**Gracz idealny**: gracz grający według rozwiązania gry. W pozycji wygranej wybiera ruch zachowujący wygraną, w przegranej najdłuższą obronę. W meczach wilk idealny losuje spośród ruchów optymalnych, żeby partie nie były identyczne.

**Gracz losowy**: wybiera jednostajnie losowy legalny ruch. Najsłabszy punkt odniesienia.

**Indeks stanu**: liczba jednoznacznie opisująca pozycję (ustawienie owiec, pole wilka, strona na ruchu). Wszystkich indeksów jest 2 301 440, osiągalnych ze startów 1 788 326.

**Negamax**: zapis przeszukiwania gry dwuosobowej, w którym wartość pozycji liczymy zawsze z perspektywy strony na ruchu. Wartość dziecka dla przeciwnika zmienia znak: najlepszy ruch to ten, który maksymalizuje −V(dziecko).

**Odległość do końca** (depth, d): liczba półruchów do końca partii przy idealnej grze obu stron (najszybsza wygrana, najdłuższa obrona). Maksymalnie 44.

**Pozycja decyzyjna**: pozycja wygrana dla owiec, w której owce są na ruchu i do której dochodzi się przy idealnej grze owiec przeciw dowolnemu wilkowi, razem z jej dziećmi. Tu sieć musi wybrać dobrze, bo błąd oddaje wygraną.

**Pozycja osiągalna**: pozycja, do której można dojść legalnymi ruchami z jednego z 8 startów (4 kolumny wilka razy strona zaczynająca).

**Półruch** (ply): ruch jednej strony. Pełny ruch to półruch wilka i półruch owiec.

**Solver**: program liczący rozwiązanie gry (wartość i odległość dla każdej pozycji). W projekcie jest nauczycielem przy uczeniu nadzorowanym i sędzią przy ocenie, nigdy graczem w meczach sieci.

**Utrzymanie wygranej** (keep_win): odsetek pozycji wygranych dla danej strony, w których ruch sieci prowadzi do pozycji nadal wygranej. Główna miara jakości gry w projekcie; liczona na wszystkich pozycjach testowych albo tylko na decyzyjnych.

**Wartość pozycji** (v): wynik gry przy idealnej grze, z perspektywy strony na ruchu: +1 wygrana, −1 przegrana. W tej grze nie ma remisów. Przy idealnej grze owce wygrywają z każdego standardowego startu.

**Wilk i owce** (Fox and Hounds): gra na ciemnych polach szachownicy 8 × 8. Cztery owce ruszają się po skosie tylko do przodu, wilk po skosie w obie strony. Wilk wygrywa, gdy dojdzie do wiersza startowego owiec; owce wygrywają, gdy zablokują wilka.

## Sieci neuronowe i uczenie nadzorowane

**Adam**: optymalizator, który dla każdej wagi osobno śledzi średnią gradientu (jak momentum) i średnią jego kwadratu, i dzieli krok przez pierwiastek z tej drugiej. Wagi o małych gradientach dostają przez to większe kroki.

**Aktywacja** (funkcja aktywacji): nieliniowa funkcja stosowana po warstwie liniowej. Bez niej kilka warstw liniowych składa się w jedną warstwę liniową. W projekcie ReLU w warstwach ukrytych i tanh na wyjściu (wynik w przedziale od −1 do 1, tak jak wartość pozycji).

**Autoenkoder**: sieć ucząca się odtwarzać swoje wejście przez wąskie gardło (kod). Enkoder ściska pozycję do kodu, dekoder odtwarza z niego pozycję. Kod jest nauczoną reprezentacją pozycji, bez użycia etykiet.

**Batch** (paczka, mini-batch): grupa przykładów, dla której liczymy jeden gradient i robimy jeden krok optymalizatora. W projekcie zwykle 256 pozycji.

**Cel A i cel B**: dwa warianty wartości, której uczy się sieć. Cel A to sam znak wyniku (±1). Cel B to znak przeskalowany odległością do końca: v · (1 − 0,5 · d / 44). Szybsza wygrana ma wyższą wartość, dłuższa obrona mniej ujemną, więc sieć ma powód grać szybko i bronić się długo.

**Dropout**: w czasie treningu losowo zeruje część neuronów (z prawdopodobieństwem p), żeby sieć nie polegała na pojedynczych neuronach. Przy ocenie (`model.eval()`) jest wyłączony.

**Early stopping**: zatrzymanie treningu, gdy strata walidacyjna przestaje maleć przez kilka epok (cierpliwość, patience), i powrót do wag z najlepszej epoki.

**Embedding**: wektor liczb opisujący obiekt (tu: pozycję), w którym podobne obiekty leżą blisko siebie. Warstwa ukryta wytrenowanej sieci daje embedding pozycji.

**Entropia krzyżowa** (BCE, binary cross-entropy): strata dla wyjść zero-jedynkowych, −[x · log x̂ + (1 − x) · log(1 − x̂)]. Używana przy odtwarzaniu bitów pozycji w autoenkoderze; w PyTorchu w wersji dla wyjść bez sigmoidy (`BCEWithLogitsLoss`).

**Ensemble** (ensembling): uśrednianie odpowiedzi kilku sieci wytrenowanych z różnymi ziarnami. Błędy pojedynczych sieci częściowo się znoszą, więc wariancja wyniku maleje; o tym, jak bardzo, decyduje korelacja ich błędów.

**Epoka**: jedno przejście przez cały zbiór treningowy.

**Fine-tuning** (dostrajanie): dalsze uczenie wytrenowanej sieci albo jej części na nowym zadaniu. Zamrożony enkoder nie zmienia wag, odmrożony uczy się razem z nową głową.

**Funkcja straty** (loss): liczba mówiąca, jak bardzo wynik sieci różni się od celu. W projekcie głównie błąd średniokwadratowy (MSE), dla autoenkodera binarna entropia krzyżowa (BCE).

**Gradient**: wektor pochodnych straty po wszystkich wagach. Wskazuje kierunek najszybszego wzrostu straty, więc krok robimy w przeciwną stronę.

**Harmonogram kroku po plateau** (ReduceLROnPlateau): zmniejszanie kroku uczenia, gdy strata walidacyjna przestaje się poprawiać. W projekcie krok Adama mnoży się przez 0,3 po każdej epoce bez poprawy. Duży krok na początku szybko schodzi w dolinę straty, mniejszy później pozwala dojść bliżej jej dna.

**Kernel** (filtr, jądro konwolucji): mała macierz wag (tu 3 × 3) przesuwana po planszy. W każdym miejscu liczy ważoną sumę sąsiednich pól.

**Konwolucja**: warstwa stosująca ten sam kernel w każdym miejscu obrazu. Ma dużo mniej wag niż warstwa w pełni połączona i z założenia patrzy na sąsiedztwo pól (inductive bias).

**Kodowanie one-hot**: zapis wyboru jednej z n możliwości jako wektora n zer z jedną jedynką. Pole wilka to jedna z 32 możliwości, więc 32 bity.

**Kodowanie pozycji**: zamiana pozycji na liczby dla sieci. Wektor 65 liczb (32 bity owiec, 32 bity one-hot wilka, 1 bit strony na ruchu) dla sieci w pełni połączonej, obraz 3 × 8 × 8 (kanał owiec, kanał wilka, kanał strony) dla sieci konwolucyjnej.

**Krok uczenia** (learning rate, lr): mnożnik gradientu w kroku optymalizatora. Za duży powoduje skoki straty, za mały powolne uczenie. Harmonogram kroku (scheduler) zmniejsza go w trakcie treningu, np. gdy strata walidacyjna stoi w miejscu.

**Luka między treningiem a walidacją**: różnica straty walidacyjnej i treningowej. Duża i rosnąca luka to objaw przeuczenia; w projekcie przy pełnym zbiorze strata walidacyjna jest ok. 1,6 razy większa od treningowej, przy 1% danych kilkaset razy.

**Mapa cech** (feature map): wynik jednego kernela na całej planszy. Pokazuje, w których miejscach kernel „widzi” swój wzorzec.

**Momentum**: modyfikacja spadku gradientu, w której krok jest średnią ruchomą poprzednich gradientów. Wygładza drgania i przyspiesza ruch w stałym kierunku.

**Nadzorowane uczenie**: uczenie na parach (wejście, poprawna odpowiedź). Tu odpowiedzi daje solver.

**Normalizacja i standaryzacja**: przeskalowanie wejść, np. do średniej 0 i odchylenia 1. Pomaga, gdy wejścia mają bardzo różne skale. Bity 0 i 1 mają już wspólną skalę.

**Padding**: dopisanie zer wokół obrazu przed konwolucją, żeby mapa cech miała ten sam rozmiar co plansza i żeby pola przy krawędzi też były środkiem kernela.

**PCA** (analiza głównych składowych): rzut danych na kilka kierunków o największej wariancji. Pozwala narysować wielowymiarowe wektory (wejście, warstwę ukrytą) na płaszczyźnie.

**Pooling**: zmniejszenie mapy cech przez wzięcie maksimum albo średniej z małych okienek. Daje odporność na małe przesunięcia, ale gubi dokładne położenie.

**Propagacja wsteczna** (backpropagation): liczenie gradientu straty po wszystkich wagach regułą łańcuchową, od wyjścia do wejścia. W PyTorchu robi to autograd (`loss.backward()`).

**Przeuczenie** (overfitting): sieć dobrze pasuje do danych treningowych, a gorzej do nowych. Objaw: strata treningowa dalej spada, a walidacyjna rośnie, i rośnie różnica między miarami na treningu i teście.

**Regresja logistyczna**: model liniowy z sigmoidą na wyjściu do klasyfikacji dwuklasowej. W projekcie punkt odniesienia: pokazuje, ile da się osiągnąć bez warstw ukrytych.

**Regularyzacja L2** (weight decay, λ): dodatkowa kara za duże wagi, λ · suma kwadratów wag. Ogranicza przeuczenie, ale zbyt duża λ psuje dopasowanie.

**SGD** (stochastyczny spadek gradientu): krok wag przeciwnie do gradientu policzonego na losowej paczce danych, a nie na całym zbiorze.

**Sieć w pełni połączona** (MLP, `ValueMLP`): kolejne warstwy, w których każdy neuron łączy się z każdym neuronem poprzedniej warstwy. W projekcie 65 → 128 → 64 → 1, 16 769 wag.

**Sieć konwolucyjna** (CNN, `ValueCNN`): sieć, której pierwsze warstwy to konwolucje na planszy jako obrazie.

**Sieć wartości** (value network): sieć, która dla pozycji zwraca jedną liczbę: jak dobra jest pozycja dla strony na ruchu. Ruch wybieramy, oceniając siecią wszystkie pozycje po ruchu.

**t-SNE**: nieliniowa metoda rysowania wielowymiarowych danych na płaszczyźnie, która zachowuje sąsiedztwo punktów. Dobrze pokazuje skupiska, ale odległości między skupiskami nic nie znaczą.

**Tensor**: wielowymiarowa tablica liczb, podstawowy typ danych w PyTorchu. Pozycja to tensor o kształcie (65,) albo (3, 8, 8), paczka pozycji dodaje wymiar na początku.

**Wagi przykładów** (path weights, ×30): mnożnik straty dla wybranych przykładów. Pozycje decyzyjne liczą się 30 razy mocniej niż pozostałe, bo w nich błąd kosztuje partię.

**Zbiory treningowy, walidacyjny i testowy**: podział danych 80/10/10. Na treningowym sieć się uczy, na walidacyjnym wybieramy hiperparametry i moment zatrzymania, na testowym raz, na końcu, mierzymy wynik.

**Wąskie gardło** (bottleneck): warstwa o małej liczbie neuronów albo kanałów, przez którą musi przejść cała informacja. Kod autoenkodera (k liczb zamiast 65 bitów) i konwolucja 1 × 1 w `ValueCNN`, która zmniejsza 24 kanały do 4.

**Ziarno** (seed): liczba ustawiająca generator losowy. To samo ziarno daje te same wagi początkowe i kolejność paczek, więc wynik da się powtórzyć. Różne ziarna pokazują, ile wyniku jest przypadkiem.

## Uczenie ze wzmocnieniem

**Bufor powtórek** (replay buffer): pamięć ostatnich pozycji z celami, z której losujemy paczki do treningu. Zmniejsza zależność między kolejnymi krokami uczenia.

**Eksploracja ε-zachłanna**: z prawdopodobieństwem ε ruch losowy, w przeciwnym razie najlepszy według sieci. Bez losowych ruchów sieć grałaby ciągle te same partie.

**Łańcuch Markowa**: proces, w którym następny stan zależy tylko od obecnego, a nie od drogi, którą do niego doszliśmy (własność Markowa).

**Monte Carlo** (w uczeniu ze wzmocnieniem): cel uczenia to wynik całej partii. Bez przybliżeń, ale z dużą wariancją, bo jedna partia to jeden losowy przebieg.

**Proces decyzyjny Markowa** (MDP): łańcuch Markowa, w którym przejście zależy też od decyzji gracza, a za przejścia są nagrody. Wilk i owce to MDP z nagrodą ±1 na końcu partii.

**Self-play**: sieć gra sama ze sobą obiema stronami i uczy się z własnych partii, bez nauczyciela.

**TD(0)**: cel uczenia to ocena sieci dla następnej pozycji (bootstrapping). Mała wariancja, ale cel jest tak dobry, jak sama sieć.

**TD(λ)**: cel to średnia ważona celów od TD(0) (λ = 0) do Monte Carlo (λ = 1). λ ustala, jak daleko w przyszłość patrzymy: małe λ ufa sieci, duże wynikowi partii.

**Uczenie ze wzmocnieniem** (reinforcement learning): uczenie z nagród za własne działania, bez poprawnych odpowiedzi podanych z góry. W projekcie jedyną nagrodą jest wynik partii.

**Współczynnik dyskontowania** (γ): mnożnik zmniejszający wartość nagrody za każdy krok opóźnienia. γ < 1 sprawia, że szybsza wygrana jest więcej warta, podobnie jak cel B.

## Miary i statystyka

**Dokładność, precyzja, czułość, F1**: miary klasyfikacji. Dokładność to odsetek trafień. Precyzja: jaki odsetek pozycji uznanych za wygrane owiec naprawdę jest wygrany. Czułość: jaki odsetek pozycji wygranych owiec sieć rozpoznała. F1 to średnia harmoniczna precyzji i czułości.

**Korelacja błędów** (ρ): jak bardzo błędy kilku sieci idą w tę samą stronę. Wariancja średniej z k sieci to ρσ² + (1 − ρ)σ²/k, więc przy ρ bliskim 1 uśrednianie prawie nic nie daje. W projekcie trzy sieci miały ρ ≈ 0,69, a ich średnia obniżyła błąd średniokwadratowy o ok. 20%.

**Macierz pomyłek**: tabela liczby pozycji według prawdziwej klasy i klasy przewidzianej.

**Niezbalansowane klasy**: jedna klasa jest dużo liczniejsza. Tu ok. 93% pozycji wygrywa wilk, więc sama dokładność jest myląca: reguła „zawsze wilk” ma 93%.

**Przedział Wilsona**: 95% przedział ufności dla odsetka (np. przegranych partii). Działa także przy wynikach bliskich 0, gdzie zwykły przedział daje ujemną dolną granicę.

**Wariancja i wartość oczekiwana**: średnia wyniku po wielu powtórzeniach i rozrzut wokół niej. Wynik jednego treningu to jedno losowanie, dlatego porównujemy kilka ziaren.

**Współczynnik determinacji** (R²): część wariancji celu wyjaśniona przez model; 1 to dopasowanie idealne, 0 to nie lepiej niż średnia.

**Zbalansowana dokładność**: średnia czułości wszystkich klas. Reguła „zawsze wilk” ma zwykłą dokładność ok. 93%, ale zbalansowaną 50%, bo na pozycjach wygranych przez owce trafia zawsze obok.

**Zgodność sąsiadów**: odsetek z k najbliższych sąsiadów pozycji (w przestrzeni wejścia albo reprezentacji), którzy mają tego samego zwycięzcę. Mierzy, czy reprezentacja układa obok siebie pozycje o podobnym wyniku; w projekcie dla 10 sąsiadów 90% na surowych bitach i 98% w embeddingu sieci wartości.
