// Smoke test of the depth-2 search with a random net: runs, and plays the best finished move.
//   node web/test_d2_smoke.mjs "$PWD/web"
import { readFileSync } from 'fs';
const W = process.argv[2];
const { MoveTable, kUs, kPASS } = await import(W + '/engine.js');
const { Search } = await import(W + '/mcts.js');
const tbl = new MoveTable(JSON.parse(readFileSync(W + '/az_moves.json', 'utf8')));
let seed = 7; const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
const fake = () => ({ value: rnd(), policy: Float32Array.from({ length: 138 }, () => 3 * rnd()),
  behavior: Float32Array.from({ length: 458 }, () => 4 * rnd()), qa: Float32Array.from({ length: 458 }, () => rnd()) });
let n = 0, evals = 0, maxEvals = 0, p1 = 0;
for (let g = 0; g < 200; ++g) {
  const deck = tbl.maxDeck.flatMap((k, r) => new Array(k).fill(r)); const hand = new Array(13).fill(0);
  const sz = 3 + Math.floor(rnd() * 12);
  for (let i = 0; i < sz; ++i) hand[deck.splice(Math.floor(rnd() * deck.length), 1)[0]]++;
  const st = { ourHand: hand, discard: new Array(13).fill(0), oppSize: 2 + Math.floor(rnd() * 12), lastMove: kPASS, side: kUs };
  const s = new Search(tbl, st, [], { sims: 1000, depth2: true, frontier: true, frSd: 0.03, stopK: 1.5 });
  let e = 0;
  for (let looks = 0; s.wantsMore(looks);) {
    const asked = s.selectLooks(); looks += Math.max(1, asked.length);
    if (!asked.length) continue;
    e += asked.length; s.applyLooks(asked.map(fake));
  }
  s.finalize();
  const mv = s.bestMove(), x = s.explain();
  if (x.reason === 'search') {
    const edge = s.root.edges.find((q) => q.moveId === mv);
    if (!s.finished(edge)) throw new Error('chosen move not finished');
    const best = Math.max(...s.root.edges.filter((q) => s.finished(q)).map((q) => q.child.value));
    if (edge.child.value !== best) throw new Error('not the best finished');
    ++n; evals += e; maxEvals = Math.max(maxEvals, e); p1 += s.phase1Looks;
  }
}
console.log(`searched ${n}: mean evals ${(evals / n).toFixed(0)}, max ${maxEvals}, mean phase-1 looks ${(p1 / n).toFixed(0)}`);
