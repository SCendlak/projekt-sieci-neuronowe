# Plan notebooków

Kolejność notebooków idzie za konspektem zajęć (kolumna „zajęcia” poniżej). Z zajęć bierzemy tylko kolejność tematów i sposób budowy notebooka: teoria ze wzorami, krótki kod, rysunek, podsumowanie i materiały. Treść, przykłady i zadania z zajęć nie trafiają do notebooków: każdy przykład dotyczy wilka i owiec, tekst nie odwołuje się do zajęć, nie ma sekcji z zadaniami ani rozwiązaniami. Tekst nie zawiera też odsyłaczy: do starej wersji (`old/`), do plików i katalogów, do nazw funkcji pomocniczych z pakietu, do innych notebooków ani do innych sekcji.

Kod w PyTorchu, scikit-learn tam, gdzie się przydaje (model liniowy jako punkt odniesienia, PCA, metryki). Wspólny kod jest w pakiecie `wio`, notebook pokazuje to, czego dotyczy jego temat. Opisy w notebookach przechodzą przez skill humanizer (na MacBooku).

| notebook | zajęcia | temat zajęć | co robimy na wilku i owcach |
|---|---|---|---|
| `01_architektura` | 1 | architektura, tensory, `Wx + b`, aktywacje, `nn.Linear`, `nn.Sequential`, `nn.Module`, klasyfikacja i regresja, po co nieliniowość, granice decyzyjne | pozycja jako tensor (wektor 65 i obraz 3 × 8 × 8), warstwa ręcznie i przez `nn.Linear`, `ValueMLP`, model liniowy (scikit-learn) kontra sieć, warstwa ukryta w PCA |
| `02_uczenie` | 2 | spadek gradientu, funkcja straty (MSE), pochodne, SGD i batch, metryki (accuracy, precyzja, czułość, F1), podział trening/walidacja/test, early stopping, seed, `Dataset`/`DataLoader` | solver jako nauczyciel, cel A i B, podział 80/10/10, trening `ValueMLP` z early stopping, macierz pomyłek, niezbalansowane klasy, utrzymanie wygranej, mecze z idealnym wilkiem |
| `03_optymalizacja_regularyzacja` | 3 | normalizacja i standaryzacja, momentum, Adam, wartość oczekiwana i wariancja, ensembling, dropout, `model.eval()` | dlaczego bity nie wymagają normalizacji, SGD kontra momentum kontra Adam, wagi pozycji decyzyjnych, dropout i L2, ensemble kilku sieci (średnia ocen), przedziały Wilsona dla partii |
| `04_konwolucje` | 4 | inductive bias, konwolucja, padding, pooling, sieć konwolucyjna, kernele, mapy cech, fine-tuning | plansza jako obraz, `ValueCNN` kontra `ValueMLP` przy podobnej liczbie parametrów, wyuczone kernele, mapy cech dla pozycji, padding na krawędzi planszy |
| `05_reprezentacje` | 7 | embedding, autoenkoder, fine-tuning enkodera | warstwa ukryta jako embedding pozycji (PCA, t-SNE ze scikit-learn), autoenkoder pozycji, sieć wartości na zamrożonym enkoderze |
| `06_rl_markow` | 6 (część o modelach Markowa) | łańcuchy Markowa, własność Markowa | gra jako proces decyzyjny Markowa, TD(λ) przez self-play bez solvera, porównanie z uczeniem nadzorowanym, uogólnianie poza rozkład treningowy |
| `00_prezentacja` | | | jedna strona: tabela wyników i gra z graczem finalnym |

Zasady tekstu: polski, bez pauz i półpauz jako interpunkcji, liczby w komentarzach wyliczane z wyników (nie wpisywane ręcznie). Zajęcia 6 (modele językowe, atencja, agenci) i VAE z zajęć 7 pomijamy, bo nie pasują do gry.
