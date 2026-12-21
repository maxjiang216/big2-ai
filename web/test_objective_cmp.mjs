// Depth 2 at 500 looks on saved CPU positions: series ranking (old) vs single game (new).
//   node web/test_objective_cmp.mjs "$PWD/web" model.onnx saved-hand.json...
import { readFileSync } from 'fs';
import { createRequire } from 'module';
const W = process.argv[2], MODEL = process.argv[3], files = process.argv.slice(4);
const ort = createRequire(W + '/')('onnxruntime-node');
const { MoveTable, kUs } = await import(W + '/engine.js');
const { Search } = await import(W + '/mcts.js');
const { requestForPly } = await import(W + '/replay.js');
const tbl = new MoveTable(JSON.parse(readFileSync(W + '/az_moves.json', 'utf8')));
const seriesTable = JSON.parse(readFileSync(W + '/series_v_gen5.json', 'utf8'));
const session = await ort.InferenceSession.create(MODEL, { intraOpNumThreads: 1 });
async function evalLeaf(feat) {
  const recent = feat.tokens.slice(-65), T = recent.length;
  const hand = new Float32Array(48), oppmax = new Float32Array(48);
  tbl.encodeExact(feat.ourHand, hand, 0); tbl.encodeThermo(feat.oppMax, oppmax, 0);
  const out = await session.run({
    tokens: new ort.Tensor('int64', BigInt64Array.from(recent.map(BigInt)), [1, T]),
    hand: new ort.Tensor('float32', hand, [1, 48]), oppmax: new ort.Tensor('float32', oppmax, [1, 48]),
    sides: new ort.Tensor('float32', Float32Array.from([feat.oppSize / 16, feat.ourSize / 16, feat.ownerToMove ? 1 : 0, (feat.myPts | 0) / 50, (feat.oppPts | 0) / 50]), [1, 5]) });
  return { value: out.value.data[0], policy: out.policy.data, behavior: out.behavior.data, qa: out.qa.data };
}
async function run(root, history, series) {
  const s = new Search(tbl, root, history, { sims: 500, training: false, seriesTable: series ? seriesTable : null, convertNet: series, depth2: true });
  for (let looks = 0; s.wantsMore(looks);) {
    const asked = s.selectLooks(); looks += Math.max(1, asked.length);
    if (asked.length) { const a = []; for (const f of asked) a.push(await evalLeaf(f)); s.applyLooks(a); }
  }
  s.finalize();
  return s.explain();
}
const nm = (id) => tbl.moves[id].name ?? String(id);
let n = 0, differ = 0, more = 0, fewer = 0;
for (const f of files) {
  const plies = JSON.parse(readFileSync(f, 'utf8')).plies;
  for (const [i, p] of plies.entries()) {
    if (p.who !== 'cpu') continue;
    const r = requestForPly(p, 500);
    const root = { ourHand: r.hand, discard: r.discard, oppSize: r.oppCount, lastMove: p.lastMove, side: kUs, myPts: r.myPts | 0, oppPts: r.oppPts | 0 };
    const a = await run(root, r.history || p.history, true);
    const b = await run({ ...root, myPts: 49, oppPts: 49 }, r.history || p.history, false);
    if (a.reason !== 'search') continue;
    ++n;
    if (a.moveId !== b.moveId) {
      ++differ;
      const ca = tbl.moves[a.moveId].total, cb = tbl.moves[b.moveId].total;
      if (cb > ca) ++more; if (cb < ca) ++fewer;
      const hv = (x, id) => { const c = x.candidates.find((q) => q.moveId === id); return c ? (100 * c.handValue).toFixed(0) : '?'; };
      console.log(`${f.split('/').pop()} ply ${i + 1}: series picks ${nm(a.moveId)} (${ca} cards, hand ${hv(a, a.moveId)}%), single game picks ${nm(b.moveId)} (${cb} cards, hand ${hv(b, b.moveId)}%)`);
    }
  }
}
console.log(`${n} searched CPU positions: different move in ${differ}; single game plays more cards in ${more}, fewer in ${fewer}`);
