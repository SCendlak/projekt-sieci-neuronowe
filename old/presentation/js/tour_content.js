// Treść przewodnika „Jak sieć podjęła decyzję”.
//
// TEN PLIK MOŻNA SWOBODNIE EDYTOWAĆ. Każdy krok ma:
//   title           tytuł okna opisu,
//   targets         co zostaje jasne: 'board' (plansza), 'viz' (scena sieci), 'bars' (oceny ruchów),
//                   'caption' (pasek na dole), 'topbar' (pasek u góry); pusta lista = okno na środku,
//   board           co pokazuje plansza: 'before' (pozycja przed decyzją), 'moves' (legalne ruchy),
//                   'child' (pozycja po pokazywanym ruchu), 'chosen' (wybrany ruch), 'after' (stan gry teraz),
//   scene           { progress: 0..4 (ile warstw sieci „przepłynęło”), focus: numery jasnych warstw
//                   (0 wejście, 1 i 2 ukryte, 3 wyjście) albo null = wszystkie },
//   bars            'none' (pusty panel ocen), 'all' (oceny wszystkich ruchów), 'ideal' (oceny + rozwiązanie gry),
//   what(d), why(d) dwa akapity: „co się dzieje” i „dlaczego tak”; d to liczby z tej decyzji (opis niżej),
//   extra(d)        opcjonalny dodatkowy HTML (np. schemat), skip(d) opcjonalnie: true = pomiń krok.
//
// Najważniejsze pola d: side ('wilk' albo 'owce'), sideGen ('wilka', 'owiec'), player (nazwa gracza),
// oppSide, wolfSq, sheepSqs, nMoves, movesList, chosen, chosenScore, second, secondScore, sideBit, sideAfter,
// h1Active, h2Active, p1, p2, p3, pTotal, e0, e1, e2, v, isSearch, depth, evaluated, scoresList,
// ideal (null albo { verb, plies, nWinning, optimal }), kind ('rl' albo 'sup'), facts (data/facts.json),
// num(x) (liczba z odstępem tysięcy), pct(x), fmt(x) (+0,87).
// Zasada stylu: bez pauz i półpauz jako znaków interpunkcyjnych.

export const STEPS = [
  {
    title: 'Pozycja na planszy',
    targets: ['board'],
    board: 'before',
    scene: { progress: 0, focus: [] },
    bars: 'none',
    what: (d) => `Na ruchu jest ${d.side} (gracz: ${d.player}). Wilk stoi na ${d.wolfSq}, owce na ${d.sheepSqs}.`,
    why: (d) => 'Sieć dostaje wyłącznie tę pozycję i informację, kto ma ruch. Nie pamięta wcześniejszych ruchów ani nie zna planu przeciwnika.',
  },
  {
    title: 'Legalne ruchy',
    targets: ['board'],
    board: 'moves',
    scene: { progress: 0, focus: [] },
    bars: 'none',
    what: (d) => `Reguły gry dają ${d.nMoves} ${d.nMoves === 1 ? 'legalny ruch' : 'legalne ruchy'}: ${d.movesList}. Podświetlone pola to możliwe cele.`,
    why: () => 'Ruchy generuje zwykły kod z regułami gry, sieć ich nie wymyśla. Zadanie sieci jest prostsze: ocenić, dokąd prowadzi każdy z tych ruchów.',
  },
  {
    title: 'Kodowanie pozycji: 65 wejść',
    targets: ['viz', 'board'],
    board: 'child',
    scene: { progress: 1, focus: [0] },
    bars: 'none',
    what: (d) => `Pokazujemy wybrany ruch ${d.chosen}. Pozycję po tym ruchu zamieniamy na 65 liczb: ${d.nSheepOn} jedynki w płaszczyźnie owiec, jedną w płaszczyźnie wilka i bit strony = ${d.sideBit} (na ruchu ${d.sideAfter}).`,
    why: () => 'Każde ciemne pole planszy to osobne wejście, ułożone w scenie tak jak na planszy. Sieć nie widzi obrazka, tylko te bity. Bit strony mówi, z czyjej perspektywy ma ocenić pozycję, bo wilk i owce mają inne ruchy.',
  },
  {
    title: 'Warstwa 1: 65 → 128, ReLU',
    targets: ['viz'],
    board: 'child',
    scene: { progress: 2, focus: [0, 1] },
    bars: 'none',
    what: (d) => `Każdy z 128 neuronów liczy W·x + b, a ReLU zamienia wartości ujemne na zero. W tej pozycji świeci ${d.h1Active} ze 128 neuronów. Warstwa ma ${d.num(d.p1)} parametrów (65 × 128 wag i 128 przesunięć).`,
    why: (d) => `ReLU jest proste i nie wygasza gradientu dla wartości dodatnich, a wagi startowe losowaliśmy metodą He, dobraną do ReLU. Z ponad 8 tysięcy połączeń rysujemy tylko ${d.e0} o największym wpływie |waga × aktywacja|.`,
  },
  {
    title: 'Warstwa 2: 128 → 64, ReLU',
    targets: ['viz'],
    board: 'child',
    scene: { progress: 3, focus: [1, 2] },
    bars: 'none',
    what: (d) => `Druga warstwa ma ${d.num(d.p2)} parametrów; świeci ${d.h2Active} z 64 neuronów. Pomarańczowe połączenia wzmacniają następny neuron, niebieskie go osłabiają, a jasność to wielkość wkładu |waga × aktywacja|.`,
    why: () => 'Pierwsza warstwa reaguje na proste układy figur, druga składa je w bardziej złożone cechy pozycji, na przykład „wilk ma przejście za linię owiec”.',
  },
  {
    title: 'Wyjście: ocena pozycji',
    targets: ['viz'],
    board: 'child',
    scene: { progress: 4, focus: [2, 3] },
    bars: 'none',
    what: (d) => `Ostatnia warstwa (64 → 1, ${d.p3} parametrów) z tanh daje liczbę od −1 do 1: V = ${d.v}. To ocena pozycji z perspektywy strony na ruchu po ruchu, czyli ${d.oppSide}.`,
    why: (d) => (d.isSearch
      ? `Negamax: co dobre dla przeciwnika, jest złe dla nas, więc bierzemy minus. Ta sieć dodatkowo patrzy ${d.depth} półruchy do przodu, więc ocena ruchu to wynik przeszukiwania (${d.chosenScore}), a nie samo −V.`
      : `Negamax: co dobre dla przeciwnika, jest złe dla nas, więc ocena ruchu to −V = ${d.chosenScore}.`),
  },
  {
    title: 'Wszystkie kandydaty',
    targets: ['bars'],
    board: 'moves',
    scene: { progress: 4, focus: null },
    bars: 'all',
    what: (d) => `Tak samo sieć oceniła wszystkie ruchy: ${d.scoresList}.`,
    why: () => 'Oceny nie muszą być dokładnymi prawdopodobieństwami wygranej. Do wyboru ruchu liczy się tylko ich kolejność.',
  },
  {
    title: 'Wybór ruchu',
    targets: ['board', 'bars'],
    board: 'chosen',
    scene: { progress: 4, focus: null },
    bars: 'all',
    what: (d) => `Wybrany ruch: ${d.chosen} z oceną ${d.chosenScore}.${d.second ? ` Drugi w kolejności był ${d.second} (${d.secondScore}).` : ''}`,
    why: () => 'Sieć bierze ruch z najwyższą oceną (argmax), bez losowania. Ta sama pozycja zawsze daje ten sam ruch.',
  },
  {
    title: 'Ocena idealna',
    targets: ['bars'],
    board: 'chosen',
    scene: { progress: 4, focus: null },
    bars: 'ideal',
    skip: (d) => !d.ideal,
    what: (d) => `Według rozwiązania gry ruch ${d.chosen} ${d.ideal.verb} w ${d.ideal.plies} półruchach. Ruchów wygrywających było ${d.ideal.nWinning} z ${d.nMoves}. ${d.ideal.optimal ? 'Sieć wybrała ruch optymalny.' : 'Sieć nie wybrała ruchu optymalnego.'}`,
    why: (d) => `Rozwiązanie gry (analiza wsteczna ${d.facts.solver ? d.num(d.facts.solver.legal) : 'około 2 milionów'} pozycji) zna prawdziwą wartość każdej pozycji. W tej aplikacji służy tylko do porównania: sieć z niego nie korzysta.`,
  },
  {
    title: 'Skąd wzięły się wagi',
    targets: ['viz'],
    board: 'chosen',
    scene: { progress: 4, focus: null },
    bars: 'all',
    what: (d) => (d.kind === 'rl'
      ? `Sieć RL grała sama ze sobą ${d.num(d.facts.rl.games)} partii (TD(λ = ${String(d.facts.rl.lam).replace('.', ',')})), około ${Math.round(d.facts.rl.seconds / 60)} minut na jednym rdzeniu M2. Uczyła się tylko z wyników tych partii; rozwiązanie gry było wyłącznie sędzią przy ocenie.`
      : `Sieć nadzorowana uczyła się na wartościach ${d.num(d.facts.sup.n_train)} pozycji z rozwiązania gry, z wagą ×${Math.round(d.facts.sup.factor)} dla pozycji, w których owce naprawdę podejmują decyzje (około ${Math.round(d.facts.sup.seconds / 60) || 1} min treningu). W grze patrzy ${d.depth} półruchy do przodu: przy tej decyzji oceniła ${d.evaluated} pozycji.`),
    why: (d) => (d.kind === 'rl'
      ? `W ${d.num(d.facts.rl.loss_games)} partiach kontrolnych z idealnym wilkiem przegrała owcami ${d.facts.rl.losses} razy. Self-play ogląda pozycje, które powstają w rozsądnej grze, czyli tam, gdzie zapadają decyzje.`
      : `Sama sieć lepiej ocenia losowe pozycje niż sieć RL, ale myli się w kilku rzadkich pozycjach krytycznych; przeszukiwanie to naprawia. W ${d.num(d.facts.sup.loss_games)} partiach kontrolnych przegrała owcami ${d.facts.sup.losses} raz${d.facts.sup.losses === 1 ? '' : 'y'}.`),
    extra: (d) => (d.isSearch ? d.treeSvg : ''),
  },
  {
    title: 'Czego użyliśmy',
    targets: [],
    board: 'after',
    scene: { progress: 4, focus: null },
    bars: 'all',
    what: (d) => `Własnej biblioteki sieci w NumPy, napisanej od zera: warstwy, propagacja wsteczna, Adam, test gradientu (błąd względny ${d.facts.nn ? d.facts.nn.gc_max.toExponential(0) : '1e-8'}). Solvera z analizą wsteczną, uv i Jupytera do eksperymentów.`,
    why: (d) => `W przeglądarce działa ta sama sieć przepisana do JavaScriptu, a animację rysuje three.js. Test zgodności na ${d.num(d.facts.test_vectors)} pozycjach pilnuje, żeby wyniki były takie same jak w Pythonie.`,
  },
];
