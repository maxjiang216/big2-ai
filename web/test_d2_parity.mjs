// Parity of the depth-2 search with C++ under the same fake net.
//   make az_d2_parity && ./bin/az_d2_parity 500 1 200 > d2.jsonl
//   node web/test_d2_parity.mjs "$PWD/web" d2.jsonl [sims=200] [trace=-1] [ucbC=0] [frontier=0] [frSd=1] [stopK=0] [series=table.json]
// With a series table (the same one as C++ got, as JSON) both sides search as a series net does.
// HashEval below reproduces research/az_d2_parity.cpp bit for bit (64-bit math in BigInt).
import { readFileSync } from 'fs';
const W = process.argv[2];
const lines = readFileSync(process.argv[3], 'utf8').trim().split('\n').map((l) => JSON.parse(l));
const sims = +(process.argv[4] ?? 200);
const trace = +(process.argv[5] ?? -1);   // print one position's looks
const ucbC = +(process.argv[6] ?? 0);     // second phase by UCB (C++ ucb_c)
const frontier = !!+(process.argv[7] ?? 0), frSd = +(process.argv[8] ?? 1), stopK = +(process.argv[9] ?? 0);
const seriesTable = process.argv[10] ? JSON.parse(readFileSync(process.argv[10], 'utf8')) : null;
const { MoveTable, kUs } = await import(W + '/engine.js');
const { Search } = await import(W + '/mcts.js');
const tbl = new MoveTable(JSON.parse(readFileSync(W + '/az_moves.json', 'utf8')));

const M = (1n << 64n) - 1n;
const unit = (h) => {
  h = (h + 0n) & M;
  h ^= h >> 31n; h = (h * 0x9E3779B97F4A7C15n) & M; h ^= h >> 29n;
  return Math.fround(Math.fround(Number(h % 100003n)) / 100003);
};
const line = (f) => {
  let h = BigInt(f.oppSize) * 31n + BigInt(f.ourSize);
  for (const t of f.pathTokens) h = (h * 1000003n + BigInt(t) + 7n) & M;
  return h;
};
const evalHash = (f) => {
  const h = line(f);
  const qa = new Float32Array(458).fill(unit(h + 1n));
  const behavior = Float32Array.from({ length: 458 }, (_, i) => Math.fround(4 * unit(h + 100n + BigInt(i))));
  const policy = Float32Array.from({ length: 138 }, (_, i) => Math.fround(3 * unit(h + 1000n + BigInt(i))));
  return { value: unit(h), policy, behavior, qa };
};

let same = 0, looksSame = 0, worstV = 0, worstEdge = 0, clean = 0, cleanBad = 0, cleanSame = 0;
const bad = [];
lines.forEach((L, i) => {
  const st = { ourHand: L.hand.slice(), discard: L.discard.slice(), oppSize: L.opp, lastMove: L.last, side: kUs, myPts: L.my, oppPts: L.their };
  const s = new Search(tbl, st, [], { sims, depth2: true, ucbC, frontier, frSd, stopK, seriesTable });
  for (let looks = 0; s.wantsMore(looks);) {
    const asked = s.selectLooks(); looks += Math.max(1, asked.length);
    if (i === trace) console.error('B' + asked.length + asked.map((f) => ' ' + f.pathTokens.map((t) => t + '.').join('')).join(''));
    if (asked.length) s.applyLooks(asked.map(evalHash));
  }
  s.finalize();
  // C++ pins a 1-card-opponent position only on the lead (greedy shed); the web runs an
  // exact solver on leads and answers. Trees that reach one are expected to differ.
  const opp1 = !seriesTable && (function walk(n) {
    if (n.st.side === kUs && n.st.oppSize === 1 && !n.terminal && n.expanded) return true;
    return n.edges.some((e) => e.child && walk(e.child));
  })(s.root);
  const best = s.bestMove(), value = s.root.value;
  const dv = Math.abs(value - L.value);
  let de = 0, visitsDiffer = 0, missing = 0;
  for (const [m, v, n] of L.edges) {
    const e = s.root.edges.find((q) => q.moveId === m);
    if (!e) { ++missing; continue; }
    if (e.child && v >= 0) de = Math.max(de, Math.abs(e.child.value - v));
    if ((e.child ? e.child.N : 0) !== n) ++visitsDiffer;
  }
  if (s.root.edges.length !== L.edges.length) missing += Math.abs(s.root.edges.length - L.edges.length);
  worstV = Math.max(worstV, dv); worstEdge = Math.max(worstEdge, de);
  if (s.looks === L.looks) ++looksSame;
  if (best === L.best) ++same;
  const differs = best !== L.best || dv > 1e-4 || de > 1e-4 || missing || visitsDiffer;
  if (!opp1) { ++clean; if (differs) ++cleanBad; if (best === L.best) ++cleanSame; }
  if (differs)
    bad.push({ i, opp1, cpp: L.best, js: best, dv: +dv.toExponential(2), de: +de.toExponential(2), looks: [L.looks, s.looks],
      phase1: [L.phase1, s.phase1Looks], visitsDiffer, missing });
});
console.log(`${lines.length} positions: same move ${same}, same looks ${looksSame}, ` +
  `worst root value gap ${worstV.toExponential(2)}, worst root-move value gap ${worstEdge.toExponential(2)}`);
console.log(`differing in any way: ${bad.length}`);
console.log(`trees without a 1-card-opponent position: ${clean}, same move ${cleanSame}, differing in any way ${cleanBad}`);
for (const b of bad.filter((x) => !x.opp1).slice(0, 15)) console.log(JSON.stringify(b));
