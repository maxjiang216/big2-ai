// A/B test of WIDE root search for the web CPU: variant vs the shipped search,
// same net, paired deals (each deal played from both seats), series score 0-0.
//   node ab_wide.mjs <arm> <pairs> <seed0>
// Wide search = sequential halving: look at every legal root move equally, drop
// the worse half, share the remaining budget among survivors, repeat.
// Arm name: wide<sims><q|g>[d<plies>][r<percent>]
//   q  rank moves by win estimate alone
//   g  rank by log(prior) + 0.1*(50+looks)*estimate, so instinct still counts
//      (the Gumbel AlphaZero score, without the noise)
//   dN never look more than N plies past the root (d2 = our move + their reply)
//   rP stop below any line the opponent model gives < P% (product of predicted
//      reply chances). An opponent node is an exact expectation over a fixed
//      prediction, so such a line can move the root by < P points at most.
//      Exhausted branches are skipped and do not use up budget.
// MODEL=path.onnx plays another net (both sides use it).
import { readFileSync } from 'fs';
import ort from 'onnxruntime-node';
import { MoveTable, kPASS, kUs, handSize, seriesValueAfterWin } from './engine.js';
import { Search } from './mcts.js';

const [arm, pairsArg, seedArg] = process.argv.slice(2);
const spec = /^wide(\d+)([qg])(?:d(\d+))?(?:r(\d+))?$/.exec(arm);
if (!spec) throw new Error(`unknown arm ${arm}`);
const WIDE_SIMS = +spec[1], USE_PRIOR = spec[2] === 'g', MAX_DEPTH = spec[3] ? +spec[3] : Infinity;
const MIN_REACH = spec[4] ? +spec[4] / 100 : 0;
const PAIRS = parseInt(pairsArg, 10), SEED0 = parseInt(seedArg, 10), SIMS = 100;
const read = (f) => JSON.parse(readFileSync(new URL(f, import.meta.url), 'utf8'));
const tbl = new MoveTable(read('./az_moves.json'));
const series = read('./series_v_gen5.json');
const session = await ort.InferenceSession.create(process.env.MODEL ?? new URL('./model.onnx', import.meta.url).pathname,
  { intraOpNumThreads: 1, interOpNumThreads: 1 });

class Variant extends Search {
  selectEdge(n) {
    if (this.path.length > MAX_DEPTH) return null;   // at the cap: back up as is
    if (MIN_REACH) return this.selectBounded(n);
    if (n !== this.root || !this.alive) return super.selectEdge(n);
    // Least-examined survivor; ties go to the better prior.
    return this.alive.reduce((a, b) => {
      const d = (b.child?.N ?? 0) - (a.child?.N ?? 0);
      return d < 0 || (d === 0 && b.prior > a.prior) ? b : a;
    });
  }
  // Like the normal selection, but only among edges that can still matter.
  // A node with none left is `done`; that bubbles up as siblings finish.
  selectBounded(n) {
    if (this.path.length === 1) this.reach = 1;
    const open = (e) => !(e.child && (e.child.done || e.child.terminal));
    const N = (e) => e.child?.N ?? 0;
    const argmax = (es, f) => es.reduce((a, b) => (f(b) > f(a) ? b : a));
    let pick = null;
    if (n.st.side !== kUs) {
      const es = n.edges.filter((e) => open(e) && this.reach * e.prior >= MIN_REACH);
      if (es.length) { pick = argmax(es, (e) => e.prior / (N(e) + 1)); this.reach *= pick.prior; }
    } else if (n === this.root && this.alive) {
      // Unseen terminal children still need their one visit, so test after it.
      const es = this.alive.filter(open);
      if (es.length) pick = es.reduce((a, b) => (N(b) < N(a) || (N(b) === N(a) && b.prior > a.prior) ? b : a));
      else this.rootDone = true;
      return pick;
    } else {
      pick = super.selectEdge(n);
      if (pick && !open(pick)) {
        const es = n.edges.filter(open), c = this.cPuct * Math.sqrt(n.N + 1);
        pick = es.length ? argmax(es, (e) => (e.child?.expanded ? e.child.value : n.value) + c * e.prior / (1 + N(e))) : null;
      }
    }
    if (!pick) n.done = true;
    return pick;
  }
  score(e) {
    if (!USE_PRIOR) return e.child.value;
    return Math.log(e.prior + 1e-12) + 0.1 * (50 + e.child.N) * e.child.value / this.valueRange;
  }
  // One simulation. With a reach bound, retry until something new is evaluated.
  async step() {
    for (let tries = 0; tries < (MIN_REACH ? 200 : 1); ++tries) {
      const r = this.selectLeaf();
      if (r) { this.applyEval(await evalLeaf(r.feat)); return; }
      if (this.rootDone) return;
    }
  }
  async runWide() {
    await this.step();                               // expand the root
    const edges = this.root.edges;
    if (this.root.terminal || edges.length < 2) return;
    this.alive = edges.slice();
    const rounds = Math.ceil(Math.log2(edges.length));
    for (let k = 0; k < rounds; ++k) {
      this.rootDone = false;
      const each = Math.max(1, Math.floor((WIDE_SIMS - 1) / (rounds * this.alive.length)));
      for (let i = each * this.alive.length; i > 0 && !this.rootDone; --i) await this.step();
      this.alive.sort((a, b) => this.score(b) - this.score(a));
      this.alive.length = Math.ceil(this.alive.length / 2);
    }
  }
  bestMove() {
    return this.root.forcedWinMove === -1 && this.alive ? this.alive[0].moveId : super.bestMove();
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
  console.log(`PAIR ${arm} ${SEED0 + p} ${(a.win + b.win) / 2} ${((a.sv + b.sv) / 2).toFixed(5)}`);
}
