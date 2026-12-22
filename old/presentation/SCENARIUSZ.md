# Scenariusz pokazu: Wilk i owce, sieć neuronowa na żywo

Ściąga dla prowadzących. Pokaz trwa od 10 do 15 minut: zanim zaczniemy, na ekranie gra demo AI kontra AI; potem osoba z publiczności gra z siecią, przechodzimy przewodnikiem po jednej decyzji sieci, a na koniec idziemy drzewem ruchów po partii gościa. Miejsca na imiona osób z grupy: [OSOBA].

**Menu.** U góry są cztery zakładki: **Gra**, **Jak sieć decyduje**, **Drzewo ruchów**, **Graf gry** (aktywna jest niebieska). Z prawej: **Nowa gra** i **⚙** (szybkość animacji, ocena idealna, demo w pętli, architektura sieci, reset widoku, pełny ekran, lista skrótów). Pauza ⏸ i krok ⏭ pojawiają się w rogu sceny sieci, gdy AI animuje ruch. Klawisz **?** pokazuje wszystkie skróty.

## Przygotowanie (przed salą)

1. W katalogu projektu uruchom `scripts/present.sh`. Otworzy się domyślna przeglądarka z adresem `http://localhost:8000/`. Internet nie jest potrzebny.
2. Raz przed pokazem otwórz `http://localhost:8000/?selftest`. Powinno być **OK** (zgodność przeglądarki z Pythonem na prawie 2000 pozycjach).
3. Ustaw projektor na 1920×1080 i naciśnij **F** (pełny ekran).
4. Włącz **demo w pętli**: klawisz **D** albo ⚙ → „Demo w pętli” (albo adres `http://localhost:8000/?demo`). Sieć RL gra sama ze sobą, po każdej partii krótka pauza z wynikiem i nowa partia z losowym polem startowym wilka. W nagłówku widać licznik wyników.
5. Jeśli strona się zawiesi: odśwież (Cmd+R); gra wraca do ekranu startowego.

## Kolejność pokazu

1. **Demo w pętli** (zanim sala się zbierze). Szybkość „szybko” albo „normalnie”. Nic nie mówimy, ekran przyciąga uwagę.
2. **Wstęp** ([OSOBA], 1 min). Wyłączamy demo (**D**), wracamy do ekranu startowego (**N**). Krótko o zasadach: owce idą po skosie do przodu, wilk po skosie w każdą stronę, wilk wygrywa na dolnym wierszu, owce, gdy go zamkną. Gra jest rozwiązana: przy idealnej grze wygrywają owce.
3. **Gość gra.** Najlepiej **wilkiem** przeciw sieci RL: sieć jako owce praktycznie nie przegrywa z idealnym wilkiem, więc zobaczymy, jak zamyka wilka. Kilka ruchów z animacją: przy każdym ruchu sieci po kolei zapalają się wejścia, aktywacja przechodzi przez warstwy, a pod sceną rośnie słupek oceny.
4. **Przewodnik po decyzji** (klawisz **A**, w dowolnym momencie po ruchu sieci). Gra się zatrzymuje, ekran przyciemnia się poza tym, o czym mówimy, a okno opisu ma prawdziwe liczby z ostatniej decyzji. Dalej: **spacja** albo **→**, wstecz **←**, wyjście **Esc**. Podział kroków:

   | krok | temat | mówi |
   |---|---|---|
   | 1 | pozycja na planszy | [OSOBA] |
   | 2 | legalne ruchy (generują je reguły, nie sieć) | [OSOBA] |
   | 3 | kodowanie pozycji: 65 wejść | [OSOBA] |
   | 4 | warstwa 1: 65 → 128, ReLU | [OSOBA] |
   | 5 | warstwa 2: 128 → 64, ReLU | [OSOBA] |
   | 6 | wyjście, tanh i minus (negamax) | [OSOBA] |
   | 7 | oceny wszystkich kandydatów | [OSOBA] |
   | 8 | wybór ruchu (argmax) | [OSOBA] |
   | 9 | ocena idealna z rozwiązania gry | [OSOBA] |
   | 10 | skąd wzięły się wagi (RL albo nadzorowane) | [OSOBA] |
   | 11 | czego użyliśmy | [OSOBA] |

   Po **Esc** gra toczy się dalej od miejsca, w którym stanęła.
5. **Koniec partii gościa.** Ekran z wynikiem, liczbą półruchów i listą „momentów decydujących”, czyli ruchów, którymi gość oddał wygraną (gdy grał owcami).
6. **Drzewo ruchów** (klawisz **T**, [OSOBA], 2 do 3 min). Drzewo zaczyna się od startu partii gościa, fokus stoi na ostatniej pozycji, a zielone okruszki u góry to jego partia. Najważniejsze zdanie: **sieć nie zna tego drzewa, uczyła się tylko z partii.** Kolejność:
   * **Home** (korzeń), potem **→**: pierwszy ruch owiec ma 7 możliwości. Przy każdym ruchu: wynik z solvera, ocena sieci −V, ★ ruch idealny, 🤖 wybór sieci, czerwona ramka, gdy ruch traci wygraną. Grubość krawędzi to liczba możliwych dalszych partii.
   * Liczba na start: ze startu domyślnego jest **5,5·10³² możliwych partii** (ze wszystkich 8 startów 5,9·10³³), a owce wygrywają tylko 0,0064% z nich. Do porównania: pozycji jest tylko 1,79 mln. Gra jest łatwa do policzenia, ale nie do przejrzenia partia po partii.
   * Filtr **Strategia idealna** (strona: owce): zostaje 5,5·10¹⁷ partii i owce wygrywają **100%** z nich. Filtr **Strategia sieci RL** (owce): 3,7·10⁹ partii, owce wygrywają 8,9%: wilk, który zna słabe miejsca sieci, wygrywa wiele dalszych partii.
   * **Gdzie sieć się myli?** skacze do najbliższej pozycji, w której sieć traci wygraną (19 półruchów od startu); widać, że ocena sieci dla ruchu przegrywającego i wygrywającego jest prawie taka sama.
   * **Zagraj od tej pozycji**: gość może spróbować ograć sieć właśnie stąd (wilkiem).

   **T** albo **Esc** wraca do gry bez utraty partii; **←** i **↑ ↓** chodzą po drzewie.
7. **Graf gry** (klawisz **G**, [OSOBA], opcjonalnie, 2 do 3 min; trudniejszy w odbiorze niż drzewo). Najważniejsze zdanie: **sieć nie zna tego grafu, uczyła się tylko z partii.** Kolejność:
   * **1, przegląd.** Oś x to suma wierszy owiec P: owce idą tylko do przodu, więc gra płynie w prawo i kończy się najpóźniej po 57 półruchach. Gra jest skończona. Przycisk „Jak liczył solver” (albo **S**) wypełnia warstwy od P = 28 w dół, czyli od końca gry do startu, tak jak liczyła analiza wsteczna. Biała linia to najdłuższa idealna partia, 44 półruchy.
   * **4, policzalność.** Lejek od 76 mln ustawień przez 1,79 mln pozycji osiągalnych do tych, które sieć RL widziała w treningu (37%), i do pozycji z partii rozegranych dziś na sali (zielone paski, rosną na żywo).
   * **2, wszystkie pozycje.** 1,79 mln punktów. Włącz „partie w aplikacji”: partia gościa to cienka zielona linia w ogromnym grafie. Kliknij pozycję: typ (pewna, decyzyjna, krytyczna, przegrana), biała krawędź to ruch idealny, różowa przerywana to ruch sieci. Nakładka „krytyczne”: pozycje, w których tylko jeden ruch wygrywa; sieć trafia go w 92%.
   * **3, strategie.** Owcom do wygranej wystarcza 1523 pozycje. Zaznacz „strategia sieci RL”: niebieskie ruchy sieci są idealne, żółte inne, ale też wygrywające, a 7 czerwonych traci wygraną. Istnieje więc wilk, który ogra sieć, tylko musi trafić w te kilka pozycji.

   **G** albo **Esc** wraca do gry bez utraty partii.
8. **Zaskoczcie sieć: własna pozycja** ([OSOBA], 2 min, opcjonalnie). Klawisz **E** albo przycisk „Własna pozycja” na ekranie startowym. Najważniejsze zdanie: **sieć RL trenowała tylko na 4 polach startowych wilka; jak poradzi sobie z pozycją, której nigdy nie widziała?**
   * Kliknij przykład „Wilk na e5, zaczynają owce”: owce stoją na swoim miejscu, wilk na środku planszy. Przy idealnej grze owce wygrywają, ale etykiety mówią, że pozycja jest nieosiągalna ze startów i nowa dla obu sieci. Tabelka pod spodem: na takich pozycjach sieć RL utrzymuje wygraną rzadziej niż nadzorowana.
   * **AI kontra AI**: sieć RL jako owce przegrywa z tej pozycji z idealnym wilkiem w każdej z 200 partii testowych. Potem **Otwórz w drzewie**: widać, że już pierwszy ruch owiec sieci traci wygraną.
   * Dla kontrastu przykład z zielonym znaczkiem (np. wilk na c7): też nowa pozycja, a sieć wygrywa.
   * Gość może sam postawić wilka (tryb „stawiasz: wilka”, klik na pole) i spróbować ograć sieć wilkiem.
   * Wniosek: self-play uczy świetnie grać od znanych startów, ale słabiej uogólnia; sieć nadzorowana, uczona na szerszym zbiorze pozycji, gubi się dużo rzadziej.
9. **AI kontra AI** ([OSOBA], jeśli jest czas). Na ekranie startowym rozwiń **Więcej opcji**, wybierz wilka i owce (na przykład sieć nadzorowana z przeszukiwaniem jako wilk przeciw sieci RL jako owce) i kliknij **AI kontra AI**. Przy szybkości „natychmiast” cała partia trwa kilka sekund. Gracz idealny i losowy grają bez animacji sieci, z krótkim opisem w pasku na dole. Przewodnik (**A**) działa też tutaj i zatrzymuje autogrę.
10. **Pytania.** Na koniec można znów włączyć demo (**D**).

## Skróty klawiszowe

| klawisz | działanie |
|---|---|
| ? | wszystkie skróty (nakładka) |
| F | pełny ekran |
| D | demo AI kontra AI w pętli (wł./wył.) |
| A | przewodnik „Jak sieć podjęła decyzję” (wł./wył.) |
| spacja albo → | w przewodniku: następny krok |
| ← | w przewodniku: poprzedni krok |
| Esc | wyjście z przewodnika |
| T | widok „Drzewo ruchów” (wł./wył.; Esc też zamyka) |
| → / Enter, ← | w drzewie: wejście w zaznaczony ruch, powrót do rodzica |
| ↑ / ↓, Home | w drzewie: wybór ruchu, korzeń |
| G | widok „Graf gry” (wł./wył.; Esc też zamyka) |
| 1, 2, 3, 4 | w grafie: przegląd, wszystkie pozycje, strategie, policzalność |
| S | w grafie: animacja kolejności solvera (poziomy 1 i 2) |
| R, + / − | w grafie: dopasowanie widoku, przybliżenie |
| Shift+A | statyczny widok architektury (tabela warstw i parametrów) |
| I | ocena idealna z rozwiązania gry |
| K | animacja krok po kroku (wł./wył.); spacja: następny etap |
| P | pauza animacji i autogry |
| + / − | szybkość animacji (od „natychmiast” do „bardzo wolno”) |
| R | reset widoku kamery |
| N | nowa gra (ekran startowy) |
| E | edytor pozycji („Własna pozycja”; Esc zamyka) |
| mysz | obrót sceny (przeciąganie), przybliżenie (kółko) |

## Punkty do omówienia

1. **Kodowanie wejścia.** 65 liczb: 32 bity owiec (lewa płaszczyzna, ułożona jak ciemne pola planszy), 32 bity wilka (prawa płaszczyzna, zapalony dokładnie jeden) i 1 bit strony na ruchu. Sieć nie widzi obrazka planszy, tylko te bity.
2. **Warstwy.** 65 wejść, potem 128 i 64 neurony z aktywacją ReLU (jasność neuronu to wartość aktywacji, ciemny znaczy zero), na końcu 1 neuron z tanh, który daje ocenę od −1 do 1. Połączeń jest ok. 16,6 tys.; rysujemy tylko kilkaset o największym wpływie, pomarańczowe wzmacniają, niebieskie osłabiają.
3. **Wybór ruchu.** Sieć ocenia pozycję **po** każdym możliwym ruchu. Wynik V jest z punktu widzenia przeciwnika (on jest wtedy na ruchu), więc bierzemy ruch z największym −V. To cały „algorytm gry”: żadnych reguł strategii, tylko ocena pozycji.
4. **Skąd sieć to umie: uczenie ze wzmocnieniem.** Sieć RL grała sama ze sobą półtora miliona partii i uczyła się tylko z wyników (TD(λ)). Rozwiązania gry nie widziała.
5. **RL kontra uczenie nadzorowane.** Sieć nadzorowana uczyła się na wartościach pozycji z rozwiązania gry i lepiej ocenia pozycje losowe, ale bez przeszukiwania gra słabiej. Większość pozycji w grze powstaje po błędach owiec, a o wyniku decydują rzadkie pozycje na ścieżce dobrej gry. Self-play ogląda właśnie je.
6. **Przeszukiwanie.** Sieć nadzorowana patrzy 3 półruchy do przodu i dopiero wtedy ocenia pozycje siecią. To naprawia jej błędy, kosztem kilkudziesięciu ocen zamiast kilku.
7. **Dlaczego owce wygrywają.** Analiza wsteczna wszystkich 2 mln pozycji pokazuje, że przy idealnej grze owce wygrywają z każdego startu: idą zwartą linią i nie zostawiają luki. Jeden błąd owiec zwykle przegrywa grę.
8. **Biblioteka od zera.** Cała sieć (warstwy, propagacja wsteczna, Adam) jest napisana w NumPy, a w przeglądarce działa ta sama sieć przepisana do JavaScriptu; test zgodności sprawdza, że wyniki zgadzają się co do 10⁻⁶.

## Edycja tekstów przewodnika

Treść kroków jest w `presentation/js/tour_content.js`: każdy krok ma tytuł, akapity „co się dzieje” i „dlaczego tak” jako krótkie funkcje z liczbami z bieżącej decyzji (na przykład `${d.h1Active}`), listę podświetlanych elementów i ustawienie planszy i sceny. Opis pól jest na początku pliku. Po zmianie wystarczy odświeżyć stronę. Liczby o treningu pochodzą z `presentation/data/facts.json` (tworzy go `scripts/export_web.py`).

## Gdyby coś poszło nie tak

* Animacja za wolna albo za szybka: **+** / **−** albo lista „Animacja” na górze. „Natychmiast” wyłącza animację, sieć rusza od razu.
* Scena obrócona: **R**.
* Przewodnik zasłania coś ważnego: **Esc** i jeszcze raz **A**.
* Gość chce przerwać: **N** (nowa gra).
