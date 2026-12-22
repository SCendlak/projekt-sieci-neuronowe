# Wilk i owce, wersja Now: PyTorch tokiem zajęć

Sieć neuronowa ucząca się gry w wilka i owce, zbudowana w PyTorchu (i scikit-learn tam, gdzie się przydaje), w kolejności tematów z zajęć z sieci neuronowych i deep learningu. Poprzednia wersja (sieć napisana od zera w NumPy, aplikacja prezentacyjna, sprawozdanie) jest w `../old/`.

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
| `train` | pętla treningowa: `DataLoader`, epoki, walidacja, early stopping, L2 |
| `draw` | rysowanie planszy |
