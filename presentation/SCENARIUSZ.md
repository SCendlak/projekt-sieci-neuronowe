# Scenariusz pokazu: Wilk i owce, sieć neuronowa na żywo

Ściąga dla prowadzących. Pokaz trwa od 8 do 12 minut: osoba z publiczności gra z siecią na projektorze, a my komentujemy, co dzieje się w sieci.

## Przygotowanie (przed salą)

1. W katalogu projektu uruchom `scripts/present.sh`. Otworzy się przeglądarka z adresem `http://localhost:8000/`. Internet nie jest potrzebny.
2. Raz przed pokazem otwórz `http://localhost:8000/?selftest`. Powinno być **OK** (zgodność przeglądarki z Pythonem na prawie 2000 pozycjach).
3. Ustaw projektor na 1920×1080 i naciśnij **F** (pełny ekran). Szybkość animacji: „normalnie”.
4. Jeśli strona się zawiesi: odśwież (Cmd+R); gra wraca do ekranu startowego.

## Kolejność pokazu

1. **Ekran startowy** (30 s). Krótko o zasadach: owce idą po skosie do przodu, wilk po skosie w każdą stronę, wilk wygrywa na dolnym wierszu, owce, gdy go zamkną. Gra jest rozwiązana: przy idealnej grze wygrywają owce.
2. **Wybór strony.** Najlepiej, żeby gość grał **wilkiem** przeciw sieci RL: sieć jako owce nie przegrała żadnej z 10 000 partii z idealnym wilkiem, więc zobaczymy, jak zamyka wilka. Jeśli gość chce grać owcami, uprzedź, że sieć jako wilk natychmiast wykorzysta błąd.
3. **Kilka ruchów z animacją.** Przy każdym ruchu sieci po kolei: zapalają się wejścia (pozycja po ruchu kandydata), aktywacja przechodzi przez warstwy, wyjście daje ocenę, a pod sceną rośnie słupek. Na końcu wybrany ruch jest podświetlony na planszy i na wykresie.
4. **Jeden ruch krok po kroku.** Naciśnij **K**, potem **spacja** przed każdym etapem: wejście, warstwa 1, warstwa 2, wyjście. To dobry moment na punkty 1 do 3 poniżej. Potem **K** jeszcze raz, żeby wrócić do zwykłej animacji.
5. **Tryb architektury** (**A**). Statyczny widok z podpisami: rozmiary warstw, aktywacje, liczba parametrów (razem 16 769). Punkt 2 i 3.
6. **Ocena idealna** (**I**). Obok oceny sieci pojawia się prawdziwy wynik z rozwiązania gry: wygrana lub przegrana w n półruchach. Pokaż, że sieć wybiera ruch wygrywający, choć nigdy nie widziała rozwiązania (sieć RL). Punkt 4.
7. **Koniec gry.** Ekran z wynikiem, liczbą półruchów i listą „momentów decydujących”, czyli ruchów, którymi gość oddał wygraną (jeśli grał owcami). Punkt 5.
8. Jeśli jest czas: **Jeszcze raz**, tym razem przeciwnik „Sieć nadzorowana + przeszukiwanie”. W panelu ocen widać, ile pozycji sieć oceniła w przeszukiwaniu. Punkt 6.

## Skróty klawiszowe

| klawisz | działanie |
|---|---|
| F | pełny ekran |
| A | tryb architektury |
| I | ocena idealna z rozwiązania gry |
| K | tryb krok po kroku (wł./wył.) |
| spacja | w trybie krok po kroku: następny etap; poza nim: pauza |
| P | pauza animacji |
| + / − | szybkość animacji (od „natychmiast” do „bardzo wolno”) |
| R | reset widoku kamery |
| N | nowa gra (ekran startowy) |
| mysz | obrót sceny (przeciąganie), przybliżenie (kółko) |

## Punkty do omówienia

1. **Kodowanie wejścia.** 65 liczb: 32 bity owiec (lewa płaszczyzna, ułożona jak ciemne pola planszy), 32 bity wilka (prawa płaszczyzna, zapalony dokładnie jeden) i 1 bit strony na ruchu. Sieć nie widzi obrazka planszy, tylko te bity.
2. **Warstwy.** 65 wejść, potem 128 i 64 neurony z aktywacją ReLU (jasność neuronu to wartość aktywacji, ciemny znaczy zero), na końcu 1 neuron z tanh, który daje ocenę od −1 do 1. Połączeń jest ok. 16,6 tys.; rysujemy tylko kilkaset o największym wpływie, pomarańczowe wzmacniają, niebieskie osłabiają.
3. **Wybór ruchu.** Sieć ocenia pozycję **po** każdym możliwym ruchu. Wynik V jest z punktu widzenia przeciwnika (on jest wtedy na ruchu), więc bierzemy ruch z największym −V. To cały „algorytm gry”: żadnych reguł strategii, tylko ocena pozycji.
4. **Skąd sieć to umie: uczenie ze wzmocnieniem.** Sieć RL grała sama ze sobą półtora miliona partii i uczyła się tylko z wyników (TD(λ)). Rozwiązania gry nie widziała. Mimo to jako owce nie przegrała żadnej z 10 000 partii z idealnym wilkiem.
5. **RL kontra uczenie nadzorowane.** Sieć nadzorowana uczyła się na wartościach wszystkich 1,7 mln pozycji z rozwiązania gry i lepiej ocenia pozycje losowe, ale gra słabiej bez przeszukiwania. Większość pozycji w grze powstaje po błędach owiec, a o wyniku decydują rzadkie pozycje na ścieżce dobrej gry. Self-play ogląda właśnie je.
6. **Przeszukiwanie.** Sieć nadzorowana patrzy 3 półruchy do przodu i dopiero wtedy ocenia pozycje siecią. To naprawia jej błędy, kosztem kilkudziesięciu ocen zamiast kilku.
7. **Dlaczego owce wygrywają.** Analiza wsteczna wszystkich 2 mln pozycji pokazuje, że przy idealnej grze owce wygrywają z każdego startu: idą zwartą linią i nie zostawiają luki. Najdłuższa idealna partia ma 44 półruchy. Jeden błąd owiec zwykle przegrywa grę.
8. **Biblioteka od zera.** Cała sieć (warstwy, propagacja wsteczna, Adam) jest napisana w NumPy, a w przeglądarce działa ta sama sieć przepisana do JavaScriptu; test zgodności sprawdza, że wyniki zgadzają się co do 10⁻⁶.

## Gdyby coś poszło nie tak

* Animacja za wolna albo za szybka: **+** / **−** albo lista „Animacja” na górze. „Natychmiast” wyłącza animację, sieć rusza od razu.
* Scena obrócona: **R**.
* Gość chce przerwać: **N** (nowa gra).
