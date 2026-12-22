// The series net, fed as worker.js feeds it, should on average agree with the score table it
// ships with: over random deals, its value for the player about to lead is close to v[a][b].
//   node test_series_net.mjs
import { readFileSync } from 'fs';
import { createRequire } from 'module';
import assert from 'assert/strict';
import { MoveTable } from './engine.js';
const ort = createRequire(import.meta.url)('onnxruntime-node');
const read = (f) => JSON.parse(readFileSync(new URL(f, import.meta.url), 'utf8'));
const tbl = new MoveTable(read('./az_moves.json')), v = read('./series_v.json');
const net = await ort.InferenceSession.create(new URL('./model_series.onnx', import.meta.url).pathname, { intraOpNumThreads: 1 });
let seed = 5;
const rnd = () => { seed = (Math.imul(seed, 1103515245) + 12345) >>> 0; return seed / 2 ** 32; };
const N = 400;
for (const [a, b] of [[0, 0], [30, 5], [5, 30], [45, 45], [10, 48], [48, 10]]) {
  let sum = 0;
  for (let i = 0; i < N; ++i) {
    const deck = tbl.maxDeck.flatMap((k, r) => new Array(k).fill(r)), h = new Array(13).fill(0);
    for (let k = 0; k < 16; ++k) h[deck.splice(Math.floor(rnd() * deck.length), 1)[0]]++;
    const hand = new Float32Array(48), oppmax = new Float32Array(48);
    tbl.encodeExact(h, hand, 0);
    tbl.encodeThermo(tbl.oppMaxCounts(h, new Array(13).fill(0)), oppmax, 0);
    const out = await net.run({
      tokens: new ort.Tensor('int64', new BigInt64Array(0), [1, 0]), hand: new ort.Tensor('float32', hand, [1, 48]),
      oppmax: new ort.Tensor('float32', oppmax, [1, 48]),
      sides: new ort.Tensor('float32', Float32Array.from([1, 1, 1, a / 50, b / 50]), [1, 5]) });
    sum += out.value.data[0];
  }
  const mean = sum / N;
  console.log(`${a}-${b}: net ${mean.toFixed(3)}, table ${v[a][b].toFixed(3)}`);
  assert.ok(Math.abs(mean - v[a][b]) < 0.05);
}
console.log('web series net: ALL PASS');
