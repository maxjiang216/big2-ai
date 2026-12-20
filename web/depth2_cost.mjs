// Cost of a full depth-2 search (every move x every reply class, net value after
// the reply) against the shipped 100-sim search, on self-play positions.
//   node depth2_cost.mjs <games> <seed0> [raw]   -> "D2 {json}" per decision
// Hand-win scale throughout (win 1, loss 0). star* = Star1 pruning: replies in
// order of probability, drop a move once even winning every unseen reply could not
// beat the best move so far. Evaluations are counted, not simulated.
import { readFileSync } from 'fs';
import ort from 'onnxruntime-node';
import { MoveTable, kPASS, kUs, handSize, azTransition } from './engine.js';
import { Search } from './mcts.js';

const [GAMES, SEED0] = process.argv.slice(2, 4).map(Number);
const RAW = process.argv[4] === 'raw';   // measure without merging replies
const read = (f) => JSON.parse(readFileSync(new URL(f, import.meta.url), 'utf8'));
const tbl = new MoveTable(read('./az_moves.json'));
const session = await ort.InferenceSession.create(new URL('./model.onnx', import.meta.url).pathname,
  { intraOpNumThreads: 1, interOpNumThreads: 1 });
async function net(st, toks) {
  const tokens = BigInt64Array.from(toks.slice(-65), BigInt), h = new Float32Array(48), o = new Float32Array(48);
  tbl.encodeExact(st.ourHand, h, 0);
  tbl.encodeThermo(tbl.oppMaxCounts(st.ourHand, st.discard), o, 0);
  const r = await session.run({
    tokens: new ort.Tensor('int64', tokens, [1, tokens.length]), hand: new ort.Tensor('float32', h, [1, 48]),
    oppmax: new ort.Tensor('float32', o, [1, 48]),
    sides: new ort.Tensor('float32', Float32Array.from([st.oppSize / 16, handSize(st.ourHand) / 16, st.side === kUs ? 1 : 0, 0, 0]), [1, 5]),
  });
  return { value: r.value.data[0], policy: r.policy.data, behavior: r.behavior.data, qa: r.qa.data };
}
class Depth2 extends Search {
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
}
const toks = (e) => (e.fusedPass ? [e.moveId, kPASS] : [e.moveId]);

async function depth2(s, history) {
  const moves = [];
  let raw = 1;
  s.path = [];
  for (const e of s.root.edges.slice().sort((a, b) => b.prior - a.prior)) {
    const c = s.resolveChild(s.root, e), h1 = history.concat(toks(e));
    const leaf = async (n, h) => {           // [value, evals]
      if (n.terminal) return [n.value, 0];
      const size = handSize(n.st.ourHand);
      if (n.st.side === kUs && tbl.computeLegalMoves(n.st.ourHand, n.st.lastMove).some((m) => tbl.moves[m].total === size)) return [1, 0];
      return [(await net(n.st, h)).value, 1];
    };
    if (c.terminal || c.st.side === kUs) {   // hand over, or no reply possible
      const [v, n] = await leaf(c, h1);
      raw += n;
      moves.push({ id: e.moveId, own: 0, replies: [{ p: 1, v, n }] });
      continue;
    }
    s.pending = c;
    s.applyEval(await net(c.st, h1));
    raw += 1 + tbl.computePossibleMoves(c.st.ourHand, c.st.discard, c.st.oppSize, c.st.lastMove, false).length;
    const replies = [];
    for (const r of c.edges) {
      const g = s.resolveChild(c, r);
      const [v, n] = await leaf(g, h1.concat(toks(r)));
      replies.push({ p: r.prior, v, n });
    }
    moves.push({ id: e.moveId, own: 1, replies: replies.sort((a, b) => b.p - a.p) });
  }
  // Walk the moves under a pruning rule. U = assumed value of unseen replies.
  const run = (prune, U, tail) => {
    let evals = 1, best = -1, pick = -1;
    for (const m of moves) {
      evals += m.own;
      let v = 0, seen = 0, cut = false;
      for (const r of m.replies) {
        if (seen >= 1 - tail) break;
        evals += r.n; v += r.p * r.v; seen += r.p;
        if (prune && v + (1 - seen) * U <= best) { cut = true; break; }
      }
      if (!cut && v / seen > best) { best = v / seen; pick = m.id; }
    }
    return [evals, pick];
  };
  return { raw, full: run(false, 1, 1e-9), star: run(true, 1, 1e-9), star95: run(true, 1, 0.05), replies: moves.reduce((a, m) => a + m.replies.length, 0) / moves.length };
}

for (let g = 0; g < GAMES; ++g) {
  let a = Math.imul(SEED0 + g + 1, 0x9e3779b9) | 0;
  const rng = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), a | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32; };
  const deck = tbl.maxDeck.flatMap((k, r) => new Array(k).fill(r));
  for (let i = deck.length - 1; i > 0; --i) { const j = Math.floor(rng() * (i + 1)); [deck[i], deck[j]] = [deck[j], deck[i]]; }
  const hands = [0, 16].map((o) => { const h = new Array(13).fill(0); for (let i = 0; i < 16; ++i) h[deck[o + i]]++; return h; });
  const history = [];
  let discard = new Array(13).fill(0), turn = 0, last = kPASS;
  while (handSize(hands[0]) && handSize(hands[1])) {
    const st = { ourHand: hands[turn].slice(), discard: discard.slice(), oppSize: handSize(hands[1 - turn]), lastMove: last, side: kUs, myPts: 0, oppPts: 0 };
    const s = new Search(tbl, st, history, { sims: 100 });
    let evals = 0;
    for (let i = 0; i < 100; ++i) { const r = s.selectLeaf(); if (r) { evals++; s.applyEval(await net({ ...r.feat, discard: r.feat.oppMax.map((m, k) => tbl.maxDeck[k] - r.feat.ourHand[k] - m), side: r.feat.ownerToMove ? kUs : 1 }, r.feat.tokens)); } }
    s.finalize();
    const mv = s.bestMove();
    if (s.explain().reason === 'search') {
      const d = new Depth2(tbl, st, history, { sims: 1 });
      d.selectLeaf();
      d.applyEval(await net(st, history));
      console.log('D2 ' + JSON.stringify({ lead: last === kPASS, hand: handSize(st.ourHand), legal: d.root.edges.length, now: evals, nowPick: mv, ...(await depth2(d, history)) }));
    }
    history.push(mv);
    if (mv !== kPASS) tbl.moves[mv].cards.forEach((c, r) => { hands[turn][r] -= c; discard[r] += c; });
    last = mv; turn = 1 - turn;
  }
}
