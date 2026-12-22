// Test zgodności JS z Pythonem w node (bez przeglądarki):
//   node presentation/selftest.mjs
// Kod wyjścia 0, gdy wszystko się zgadza.

import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Net } from './js/net.js';
import { runSelftest } from './js/selftest.js';

const here = dirname(fileURLToPath(import.meta.url));
const read = (f) => JSON.parse(readFileSync(join(here, 'data', f), 'utf8'));
const t0 = performance.now();
const res = runSelftest(read('testvectors.json'), new Net(read('model_rl.json')), new Net(read('model_sup.json')),
  new Int8Array(readFileSync(join(here, 'data', 'solver.bin'))), new Uint8Array(readFileSync(join(here, 'data', 'tree.bin'))));
const secs = ((performance.now() - t0) / 1000).toFixed(1);
console.log(`selftest: ${res.ok ? 'OK' : 'BŁĄD'}; wektorów ${res.vectors}, maks. różnica wyjścia sieci ${res.maxDiff.toExponential(2)}, ` +
  `niezgodności: ruchy ${res.moves}, koniec ${res.terminal}, V_RL ${res.rl_v}, V_nadz ${res.sup_v}, ` +
  `ruch RL ${res.rl_move}, ruch nadz ${res.sup_move}, solver ${res.solver}, indeks ${res.unrank}, rodzice ${res.parents}, typ pozycji ${res.type}, ruch idealny ${res.ideal_move}, `
  + `drzewo: ruch RL ${res.tree_rl}, partie ${res.tree_games} (z ${res.tree_checked}) (${secs} s)`);
if (!res.ok) console.log(JSON.stringify(res.failures, null, 1));
process.exit(res.ok ? 0 : 1);
