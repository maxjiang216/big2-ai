// node belief_check.mjs MODEL.onnx SAVED-HAND.json — the hand head's most likely hand vs the truth, per seat,
// against a baseline from unseen counts alone. Needs a model exported with opp_hand.
import { readFileSync } from 'fs';
import ort from 'onnxruntime-node';
import { MoveTable } from './engine.js';
import { countsOf } from './replay.js';
import { mostLikelyHand, RANK_MAX } from './belief.js';
const [model, game] = process.argv.slice(2);
const tbl = new MoveTable(JSON.parse(readFileSync(new URL('./az_moves.json', import.meta.url))));
const sess = await ort.InferenceSession.create(model);
const plies = JSON.parse(readFileSync(game)).plies;
const R = ['3','4','5','6','7','8','9','10','J','Q','K','A','2'];
const show = (c) => c.flatMap((n, r) => new Array(n).fill(R[r])).join(' ');
let hits = 0, cards = 0, hitsU = 0;
for (const [i, p] of plies.entries()) for (const seat of ['cpu', 'player']) {
  const own = countsOf(seat === 'cpu' ? p.cpuHand : p.playerHand), truth = countsOf(seat === 'cpu' ? p.playerHand : p.cpuHand);
  const om = tbl.oppMaxCounts(own, p.discard);
  const hand = new Float32Array(48), oppmax = new Float32Array(48);
  tbl.encodeExact(own, hand, 0); tbl.encodeThermo(om, oppmax, 0);
  const size = truth.reduce((a, b) => a + b, 0);
  const out = await sess.run({
    tokens: new ort.Tensor('int64', BigInt64Array.from((p.history || []).slice(-65).map(BigInt)), [1, Math.min(65, (p.history || []).length)]),
    hand: new ort.Tensor('float32', hand, [1, 48]), oppmax: new ort.Tensor('float32', oppmax, [1, 48]),
    sides: new ort.Tensor('float32', Float32Array.from([size / 16, own.reduce((a, b) => a + b, 0) / 16, p.who === seat ? 1 : 0, 49 / 50, 49 / 50]), [1, 5]),
  });
  const cap = RANK_MAX.map((m, r) => Math.max(0, m - own[r] - p.discard[r]));
  const ml = mostLikelyHand(Array.from(out.opp_hand.data), size, cap);
  const hit = ml.counts.reduce((t, c, r) => t + Math.min(c, truth[r]), 0);
  // Baseline: most likely hand from unseen counts alone (each unseen card equally likely).
  const unseen = cap.reduce((a, b) => a + b, 0);
  const base = []; for (let r = 0; r < 13; ++r) for (let k = 0; k < RANK_MAX[r]; ++k) base.push(k < cap[r] ? Math.min(1, size * (cap[r] - k) / (unseen * (k + 1)) ) : 0);
  const mlU = mostLikelyHand(base, size, cap);
  hits += hit; cards += size; hitsU += mlU.counts.reduce((t, c, r) => t + Math.min(c, truth[r]), 0);
  if (i % 4 === 0 && seat === 'cpu') console.log(`ply ${i + 1} ${seat} guesses: ${show(ml.counts)}  | actual: ${show(truth)}  (${hit}/${size})`);
}
console.log(`most-likely hand right on ${hits}/${cards} cards (${(100 * hits / cards).toFixed(0)}%); unseen-count baseline ${hitsU}/${cards} (${(100 * hitsU / cards).toFixed(0)}%)`);
