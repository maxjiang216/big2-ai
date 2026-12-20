// What does a net play in the positions a person has judged?
//   node web/judge_positions.mjs <model.onnx> [sims] [verdicts.jsonl]
import { readFileSync } from 'fs';
import ort from 'onnxruntime-node';
import { MoveTable, kUs } from './engine.js';
import { Search } from './mcts.js';
import { moveLabel } from './replay.js';

const [MODEL, SIMS = 100, FILE = 'data/review/verdicts.jsonl'] = process.argv.slice(2);
const read = (f) => JSON.parse(readFileSync(new URL(f, import.meta.url), 'utf8'));
const tbl = new MoveTable(read('./az_moves.json')), seriesTable = read('./series_v_gen5.json');
const session = await ort.InferenceSession.create(MODEL, { intraOpNumThreads: 1, interOpNumThreads: 1 });
async function net(f, pts) {
  const tokens = BigInt64Array.from(f.tokens.slice(-65), BigInt), h = new Float32Array(48), o = new Float32Array(48);
  tbl.encodeExact(f.ourHand, h, 0);
  tbl.encodeThermo(f.oppMax, o, 0);
  const r = await session.run({
    tokens: new ort.Tensor('int64', tokens, [1, tokens.length]), hand: new ort.Tensor('float32', h, [1, 48]),
    oppmax: new ort.Tensor('float32', o, [1, 48]),
    sides: new ort.Tensor('float32', Float32Array.from([f.oppSize / 16, f.ourSize / 16, f.ownerToMove ? 1 : 0, pts[0] / 50, pts[1] / 50]), [1, 5]),
  });
  return { value: r.value.data[0], policy: r.policy.data, behavior: r.behavior.data, qa: r.qa.data };
}
const pct = (x) => (x === null ? '-' : `${Math.round(100 * x)}%`);
for (const line of readFileSync(FILE, 'utf8').trim().split('\n')) {
  const v = JSON.parse(line), p = v.position;
  const s = new Search(tbl, { ourHand: p.hand, discard: p.discard, oppSize: p.oppCount, lastMove: p.lastMove, side: kUs, myPts: p.myPts, oppPts: p.oppPts },
    p.history, { sims: +SIMS, seriesTable, convertNet: true });
  for (let i = 0; i < +SIMS; ++i) { const r = s.selectLeaf(); if (r) s.applyEval(await net(r.feat, [r.feat.myPts, r.feat.oppPts])); }
  s.finalize();
  const x = s.explain();
  const same = x.moveId === v.moveId;
  console.log(`\n${v.move}: judged ${v.verdict}${v.comment ? ` (${v.comment})` : ''}`);
  console.log(`  this net plays ${moveLabel(tbl.moves[x.moveId])}${same ? ', the same move' : ''}`);
  for (const c of x.candidates.slice(0, 6))
    console.log(`    ${moveLabel(tbl.moves[c.moveId]).padEnd(24)} instinct ${pct(c.prior).padStart(4)}  looks ${String(c.visits).padStart(4)}  estimate ${pct(c.value)}`);
}
