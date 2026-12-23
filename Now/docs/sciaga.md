# Ściąga: wilk i owce w jednej stronie

**Projekt w jednym zdaniu.** Uczymy sieć neuronową oceniać pozycje w grze wilk i owce; ruch to ten, po którym pozycja jest najgorsza dla przeciwnika, a jakość sprawdzamy w 1000 partii owcami z idealnym wilkiem.

## Pojęcia

| pojęcie | w jednym zdaniu |
|---|---|
| solver, analiza wsteczna | program, który rozwiązuje grę od końca i zna wynik każdej pozycji; u nas nauczyciel i sędzia |
| wartość pozycji | wynik przy idealnej grze z perspektywy strony na ruchu: +1 wygrana, −1 przegrana |
| negamax | wartość liczymy zawsze dla strony na ruchu, więc najlepszy ruch maksymalizuje −V(pozycja po ruchu) |
| sieć wartości | sieć, która dla pozycji zwraca jedną liczbę od −1 do 1: jak dobra jest pozycja |
| kodowanie pozycji | 65 bitów: 32 pola owiec, 32 pola wilka (one-hot), 1 bit strony na ruchu |
| MLP | sieć w pełni połączona 65 → 128 → 64 → 1, ReLU w środku, tanh na wyjściu, 16 769 wag |
| CNN | sieć konwolucyjna: plansza jako obraz 3 × 8 × 8, małe filtry przesuwane po polach |
| funkcja straty (MSE) | średni kwadrat różnicy między oceną sieci a celem; uczenie ją zmniejsza |
| gradient, propagacja wsteczna | kierunek zmiany wag, który najszybciej zmniejsza stratę; PyTorch liczy go sam |
| Adam | optymalizator, który dobiera krok osobno dla każdej wagi |
| harmonogram kroku | zmniejszanie kroku uczenia, gdy wynik na walidacji przestaje się poprawiać |
| trening, walidacja, test | 80/10/10: na pierwszym uczymy, na drugim wybieramy ustawienia, na trzecim raz mierzymy wynik |
| przeuczenie | sieć pamięta dane treningowe, a gorzej działa na nowych; u nas nie wystąpiło |
| early stopping | koniec uczenia, gdy walidacja przestaje się poprawiać |
| L2, dropout | regularyzacja: kara za duże wagi, losowe wyłączanie neuronów; u nas nie pomogły |
| ensemble | średnia z kilku sieci uczonych z różnymi ziarnami; błędy częściowo się znoszą |
| pozycja decyzyjna | pozycja na ścieżce dobrej gry owiec, w której zły ruch oddaje wygraną |
| utrzymanie wygranej (keep_win) | odsetek wygranych pozycji, w których ruch sieci zostawia wygraną |
| przedział Wilsona | 95% przedział ufności dla odsetka przegranych partii |
| embedding, autoenkoder | reprezentacja pozycji jako wektor; autoenkoder uczy się jej, odtwarzając pozycję |
| łańcuch Markowa | losowa gra: następny stan zależy tylko od bieżącego |
| równanie Bellmana | wartość pozycji = najlepsza wartość po ruchu; tak też liczy się rozwiązanie gry |
| self-play, TD(λ) | sieć gra sama ze sobą i uczy się z własnych ocen kolejnych pozycji i wyniku partii; λ miesza jedno z drugim |
| przeszukiwanie na d półruchów | sprawdzamy ruchy kilka półruchów naprzód, a siecią oceniamy dopiero pozycje na końcu |

## Kroki, które doprowadziły do sieci

1. **Rozwiązanie gry.** Policzyliśmy wynik każdej z 1,8 mln osiągalnych pozycji analizą wsteczną. Wiemy, że przy idealnej grze wygrywają owce, i mamy prawdziwą odpowiedź do każdej decyzji sieci.
2. **Kodowanie i architektura.** Pozycję zamieniamy na 65 bitów, a sieć ma dwie warstwy ukryte. Model liniowy nie odróżnia pozycji wygranych przez owce, więc nieliniowość jest konieczna.
3. **Dane i podział.** Wszystkie pozycje z wartościami z solvera dzielimy 80/10/10. W 93% pozycji wygrywa wilk, więc sama dokładność jest myląca.
4. **Pierwsze uczenie.** Sieć uczona na samym znaku wyniku przegrywa wszystkie 1000 partii. Cel z odległością do końca i waga ×30 dla pozycji decyzyjnych zmniejszają to do 78.
5. **Optymalizacja.** Adam wygrał z SGD i momentum, a dłuższe uczenie z harmonogramem kroku dało 28 przegranych.
6. **Kontrola przeuczenia.** Trening i test dają prawie te same wyniki, a przy 1% danych przeuczenie widać wyraźnie, więc metoda działa. L2 i dropout tylko pogarszały wynik, więc λ = 0.
7. **Ensemble.** Średnia z trzech sieci przegrywa 4 na 1000.
8. **Konwolucje.** CNN o podobnej liczbie wag po douczeniu łagodniejszym harmonogramem przegrywa 7 na 1000. Harmonogram okazał się ważniejszy niż architektura.
9. **Reprezentacje.** Warstwa ukryta sieci dobrze opisuje, kto wygrywa; autoenkoder odtwarza pozycję, ale nie zna wartości. Wstępne uczenie autoenkoderem nie pomogło.
10. **Markow i Bellman.** Losowa gra to łańcuch Markowa (owce wygrywają w ok. 10% losowych partii). Równanie Bellmana odtwarza rozwiązanie gry w 100%.
11. **Self-play bez solvera.** Sieć grała sama ze sobą 1,5 mln partii na każdą wartość λ i ziarno. λ wybraliśmy na walidacji według przegranych partii: λ = 0,4.
12. **Porównanie.** Sieć z self-play gorzej ocenia losowe pozycje (94,6% wobec 99,9%), ale gra bezbłędnie: 0 przegranych na 1000, także z nieznanych startów radzi sobie lepiej. Jest graczem finalnym.
13. **Przeszukiwanie.** Patrzenie 3 półruchy naprzód sprowadza do zera także sieć nadzorowaną, a 2 półruchy ją psują, bo wtedy ocenia pozycje, które zna słabiej.
14. **Prezentacja.** Wagi z PyTorcha działają w przeglądarce (JavaScript, test zgodności na 1959 pozycjach), a notebook 00 pokazuje wyniki i pozwala zagrać.

## Wynik w liczbach (przegrane owcami na 1000 partii z idealnym wilkiem)

sam znak 1000 → cel B i wagi 78 → Adam i harmonogram 28 → CNN 7 → ensemble 4 → **self-play TD(λ = 0,4) 0**

**Stack:** Python 3.12, PyTorch (sieci), scikit-learn (modele porównawcze, PCA, t-SNE, metryki), NumPy, pandas, Matplotlib, JupyterLab z ipywidgets, uv, pytest; prezentacja w przeglądarce: JavaScript i three.js.
