// A/B test of value-scale fixes for the web CPU: variant vs the shipped search,
// same net, paired deals (each deal played from both seats), series score 0-0.
//   node ab_scale.mjs <arm> <pairs> <seed0>
// The net estimates P(win this hand); the shipped search scores finished hands as
// P(win the series) (~0.55 for a typical win at 0-0). Mixing them makes an
// unfinished line look better than a win. Arms put both on one scale:
//   hand   ignore the series: win = 1, loss = 0
//   mix    convert the net: p*V(series | win now) + (1-p)*V(series | lose now)
//   mixc   mix, plus cPuct shrunk to the converted values' range (= convertNet)
import { readFileSync } from 'fs';
import ort from 'onnxruntime-node';
import { MoveTable, kPASS, kUs, handSize, seriesValueAfterWin } from './engine.js';
import { Search } from './mcts.js';

const [arm, pairsArg, seedArg] = process.argv.slice(2);
if (!['hand', 'mix', 'mixc'].includes(arm)) throw new Error(`unknown arm ${arm}`);
const PAIRS = parseInt(pairsArg, 10), SEED0 = parseInt(seedArg, 10), SIMS = 100;
const read = (f) => JSON.parse(readFileSync(new URL(f, import.meta.url), 'utf8'));
const tbl = new MoveTable(read('./az_moves.json'));
const series = read('./series_v_gen5.json');
const session = await ort.InferenceSession.create(new URL('./model.onnx', import.meta.url).pathname,
  { intraOpNumThreads: 1, interOpNumThreads: 1 });

class Variant extends Search {
  constructor(t, st, hist, cfg) {
    super(t, st, hist, arm === 'hand' ? { ...cfg, seriesTable: null } : arm === 'mixc' ? { ...cfg, convertNet: true } : cfg);
  }
  applyEval(ev) {
    if (arm === 'mix') {
      const w = this.winValue(this.pending.st), l = this.lossValue(this.pending.st);
      const conv = (p) => l + p * (w - l);
      ev = { ...ev, value: conv(ev.value), qa: ev.qa.map(conv) };
    }
    super.applyEval(ev);
  }
}

async function evalLeaf(f) {
  const tokens = BigInt64Array.from(f.tokens.slice(-65), BigInt);
  const hand = new Float32Array(48), oppmax = new Float32Array(48);
  tbl.encodeExact(f.ourHand, hand, 0);
  tbl.encodeThermo(f.oppMax, oppmax, 0);
  const sides = Float32Array.from([f.oppSize / 16, f.ourSize / 16, f.ownerToMove ? 1 : 0, f.myPts / 50, f.oppPts / 50]);
  const o = await session.run({
    tokens: new ort.Tensor('int64', tokens, [1, tokens.length]),
    hand: new ort.Tensor('float32', hand, [1, 48]),
    oppmax: new ort.Tensor('float32', oppmax, [1, 48]),
    sides: new ort.Tensor('float32', sides, [1, 5]),
  });
  return { value: o.value.data[0], policy: o.policy.data, behavior: o.behavior.data, qa: o.qa.data };
}

async function choose(Cls, hand, discard, oppSize, lastMove, history) {
  const s = new Cls(tbl, { ourHand: hand.slice(), discard: discard.slice(), oppSize, lastMove, side: kUs, myPts: 0, oppPts: 0 },
    history, { sims: SIMS, seriesTable: series });
  for (let i = 0; i < SIMS; ++i) { const r = s.selectLeaf(); if (r) s.applyEval(await evalLeaf(r.feat)); }
  s.finalize();
  return s.bestMove();
}

function rngFrom(seed) {
  let a = Math.imul(seed + 1, 0x9e3779b9) | 0;
  return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), a | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32; };
}
function deal(rng) {
  const deck = tbl.maxDeck.flatMap((k, r) => new Array(k).fill(r));
  for (let i = deck.length - 1; i > 0; --i) { const j = Math.floor(rng() * (i + 1)); [deck[i], deck[j]] = [deck[j], deck[i]]; }
  return [0, 16].map((o) => { const h = new Array(13).fill(0); for (let i = 0; i < 16; ++i) h[deck[o + i]]++; return h; });
}

// Result for the variant sitting in `seat`; seat 0 always leads.
async function play(deal0, seat) {
  const hands = deal0.map((h) => h.slice()), discard = new Array(13).fill(0), history = [];
  let turn = 0, last = kPASS;
  for (;;) {
    const mv = await choose(turn === seat ? Variant : Search, hands[turn], discard, handSize(hands[1 - turn]), last, history);
    history.push(mv);
    if (mv !== kPASS) {
      tbl.moves[mv].cards.forEach((c, r) => { hands[turn][r] -= c; discard[r] += c; });
      if (handSize(hands[turn]) === 0) {
        const v = seriesValueAfterWin(series, 0, 0, handSize(hands[1 - turn]));
        return turn === seat ? { win: 1, sv: v } : { win: 0, sv: 1 - v };
      }
    }
    last = mv; turn = 1 - turn;
  }
}

for (let p = 0; p < PAIRS; ++p) {
  const d = deal(rngFrom(SEED0 + p));
  const a = await play(d, 0), b = await play(d, 1);
  console.log(`PAIR ${arm} ${SEED0 + p} ${(a.win + b.win) / 2} ${((a.sv + b.sv) / 2).toFixed(5)}`);
}
