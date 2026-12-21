// A/B test of full depth-2 search, then the usual search for the web CPU: variant vs the shipped search,
// same net, paired deals (each deal played from both seats), series score 0-0.
//   node ab_d2.mjs <arm> <pairs> <seed0>
// Phase 1: every root move x every reply class, replies by probability, dropping a
// move once winning against all unseen replies could not beat the best so far
// (Star1). Always completed, even past the budget. Phase 2: the usual search with
// whatever is left of 100 evaluations. Arms differ in how the move is then picked:
//   d2eval    best win estimate
//   d2blend   log(prior) + 0.1*(50+looks)*estimate
//   *_raw     same, with no merging of equivalent replies
//   d2visits  most visits in phase 2 (phase 1 visits only reflect reply counts)
// MODEL=path.onnx plays another net (both sides use it).
import { readFileSync } from 'fs';
import ort from 'onnxruntime-node';
import { MoveTable, kPASS, kUs, handSize, seriesValueAfterWin } from './engine.js';
import { Search } from './mcts.js';

const [armArg, pairsArg, seedArg] = process.argv.slice(2);
const RAW = armArg.endsWith('_raw'), arm = armArg.replace('_raw', '');
if (!['d2eval', 'd2blend', 'd2visits'].includes(arm)) throw new Error(`unknown arm ${arm}`);
const PAIRS = parseInt(pairsArg, 10), SEED0 = parseInt(seedArg, 10), SIMS = 100;
const read = (f) => JSON.parse(readFileSync(new URL(f, import.meta.url), 'utf8'));
const tbl = new MoveTable(read('./az_moves.json'));
const series = read('./series_v_gen5.json');
const session = await ort.InferenceSession.create(process.env.MODEL ?? new URL('./model.onnx', import.meta.url).pathname,
  { intraOpNumThreads: 1, interOpNumThreads: 1 });

class Variant extends Search {
  // Undo reply merging: one edge per possible reply, with its own probability.
  expandOpp(n, qa, behavior) {
    super.expandOpp(n, qa, behavior);
    if (!RAW) return;
    n.edges = n.edges.flatMap((e) => e.members.map((id, i) => ({
      moveId: id, prior: e.memberProbs[i], child: null, fusedPass: false,
      moveValue: qa[this.tbl.moves[id].oppHead], members: [id], memberProbs: [e.memberProbs[i]],
    })));
    this.buildGroups(n);
    n.nnValue = n.value = n.edges.reduce((v, e) => v + e.prior * e.moveValue, 0);
  }
  selectEdge(n) { return this.script ? (this.script.shift() ?? null) : super.selectEdge(n); }
  // One evaluation; `script` pins the edges to follow from the root.
  async step(script = null) {
    this.script = script;
    const r = this.selectLeaf();
    if (r) { this.evals++; this.applyEval(await evalLeaf(r.feat)); }
  }
  async runWide() {
    this.evals = 0;
    await this.step();
    const edges = this.root.edges;
    if (this.root.terminal || edges.length < 2) return;
    let best = -Infinity;
    for (const e of edges.slice().sort((a, b) => b.prior - a.prior)) {
      await this.step([e]);
      const c = e.child;
      if (!c.terminal && c.st.side !== kUs) {
        const U = this.winValue(c.st);
        let sum = 0, rest = 1;
        for (const r of c.edges.slice().sort((a, b) => b.prior - a.prior)) {
          await this.step([e, r]);
          sum += r.prior * r.child.value;
          rest -= r.prior;
          if (rest > 1e-6 && sum + rest * U <= best) { e.pruned = true; break; }
        }
      }
      if (!e.pruned) best = Math.max(best, c.value);
      e.n1 = c.N;
    }
    for (let i = this.evals; i < SIMS; ++i) await this.step();
    this.ready = true;
  }
  bestMove() {
    if (this.root.forcedWinMove !== -1 || !this.ready) return super.bestMove();
    const blend = (e) => Math.log(e.prior + 1e-12) + 0.1 * (50 + e.child.N - e.n1) * e.child.value / this.valueRange;
    const score = arm === 'd2eval' ? (e) => e.child.value
      : arm === 'd2blend' ? blend
      : (e) => e.child.N - e.n1 + 1e-3 * Math.tanh(blend(e) / 100);   // blend breaks ties
    return this.root.edges.filter((e) => !e.pruned || arm === 'd2visits')
      .reduce((a, b) => (score(b) > score(a) ? b : a)).moveId;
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
    history, { sims: SIMS, seriesTable: series, convertNet: true });
  if (Cls === Variant) await s.runWide();
  else for (let i = 0; i < SIMS; ++i) { const r = s.selectLeaf(); if (r) s.applyEval(await evalLeaf(r.feat)); }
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
  console.log(`PAIR ${armArg} ${SEED0 + p} ${(a.win + b.win) / 2} ${((a.sv + b.sv) / 2).toFixed(5)}`);
}
