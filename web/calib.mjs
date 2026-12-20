// How well does the net predict its opponent's moves, and its own win chance?
// Plays shipped-CPU games vs <opp> and logs, for every turn of <opp>, what the
// CPU's behaviour head predicted from the CPU's seat (no peeking at the hand).
//   [MODEL=x.onnx] node calib.mjs <self|greedy|random> <games> <seed0>  -> "CAL {json}" lines
// Summarise with calib_summary.py.
import { readFileSync } from 'fs';
import ort from 'onnxruntime-node';
import { MoveTable, kPASS, kUs, handSize, seriesValueAfterWin } from './engine.js';
import { Search } from './mcts.js';

const [oppName, gamesArg, seedArg] = process.argv.slice(2);
if (!['self', 'greedy', 'random'].includes(oppName)) throw new Error(`unknown opponent ${oppName}`);
const GAMES = +gamesArg, SEED0 = +seedArg, SIMS = 100;
const read = (f) => JSON.parse(readFileSync(new URL(f, import.meta.url), 'utf8'));
const tbl = new MoveTable(read('./az_moves.json')), series = read('./series_v_gen5.json');
const session = await ort.InferenceSession.create(process.env.MODEL ?? new URL('./model.onnx', import.meta.url).pathname,
  { intraOpNumThreads: 1, interOpNumThreads: 1 });

async function net(hand, discard, oppSize, weMove, tokenList) {
  const tokens = BigInt64Array.from(tokenList.slice(-65), BigInt);
  const h = new Float32Array(48), o = new Float32Array(48);
  tbl.encodeExact(hand, h, 0);
  tbl.encodeThermo(tbl.oppMaxCounts(hand, discard), o, 0);
  const r = await session.run({
    tokens: new ort.Tensor('int64', tokens, [1, tokens.length]),
    hand: new ort.Tensor('float32', h, [1, 48]), oppmax: new ort.Tensor('float32', o, [1, 48]),
    sides: new ort.Tensor('float32', Float32Array.from([oppSize / 16, handSize(hand) / 16, weMove ? 1 : 0, 0, 0]), [1, 5]),
  });
  return { value: r.value.data[0], policy: r.policy.data, behavior: r.behavior.data, qa: r.qa.data };
}
async function cpuMove(hand, discard, oppSize, last, history) {
  const s = new Search(tbl, { ourHand: hand.slice(), discard: discard.slice(), oppSize, lastMove: last, side: kUs, myPts: 0, oppPts: 0 },
    history, { sims: SIMS, seriesTable: series, convertNet: true });
  for (let i = 0; i < SIMS; ++i) {
    const r = s.selectLeaf();
    if (r) s.applyEval(await net(r.feat.ourHand, discardOf(r.feat), r.feat.oppSize, r.feat.ownerToMove, r.feat.tokens));
  }
  s.finalize();
  return s.explain();
}
// Search hands back oppMax rather than the discard; invert it for net().
const discardOf = (f) => f.oppMax.map((m, r) => tbl.maxDeck[r] - f.ourHand[r] - m);

function greedyMove(hand, last) {
  let best = kPASS, bs = null;
  for (const m of tbl.computeLegalMoves(hand, last)) {
    if (m === kPASS) continue;
    const h = hand.map((c, r) => c - tbl.moves[m].cards[r]), n = handSize(h);
    const bombs = h.filter((c, r) => (r < 11 && c === 4) || (r === 11 && c === 3)).length;
    const s = [n === 0 ? 1 : 0, bombs, -n, ...h.slice(1).reverse()];
    const i = bs ? s.findIndex((x, k) => x !== bs[k]) : 0;
    if (!bs || (i >= 0 && s[i] > bs[i])) { best = m; bs = s; }
  }
  return best;
}
function rngFrom(seed) {
  let a = Math.imul(seed + 1, 0x9e3779b9) | 0;
  return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), a | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32; };
}

for (let g = 0; g < GAMES; ++g) {
  const rng = rngFrom(SEED0 + g);
  const deck = tbl.maxDeck.flatMap((k, r) => new Array(k).fill(r));
  for (let i = deck.length - 1; i > 0; --i) { const j = Math.floor(rng() * (i + 1)); [deck[i], deck[j]] = [deck[j], deck[i]]; }
  const hands = [0, 16].map((o) => { const h = new Array(13).fill(0); for (let i = 0; i < 16; ++i) h[deck[o + i]]++; return h; });
  const cpu = g % 2, discard = new Array(13).fill(0), history = [], behav = [], vals = [];
  let turn = 0, last = kPASS, result;
  for (;;) {
    const hand = hands[turn], oppSize = handSize(hands[1 - turn]);
    let mv;
    if (turn === cpu) {
      const x = await cpuMove(hand, discard, oppSize, last, history);
      mv = x.moveId;
      // Back to the hand-win scale, which is what the net claims to predict.
      const w = seriesValueAfterWin(series, 0, 0, oppSize), l = 1 - seriesValueAfterWin(series, 0, 0, handSize(hand));
      if (x.reason === 'search') vals.push([x.netValue, x.value].map((v) => +((v - l) / (w - l)).toFixed(4)));
    } else {
      mv = oppName === 'self' ? (await cpuMove(hand, discard, oppSize, last, history)).moveId
        : oppName === 'greedy' ? greedyMove(hand, last)
        : ((l) => l[Math.floor(rng() * l.length)])(tbl.computeLegalMoves(hand, last));
      const seat = hands[cpu];
      const poss = tbl.computePossibleMoves(seat, discard, handSize(hand), last, false);
      if (poss.length > 1) {
        const o = await net(seat, discard, handSize(hand), false, history);
        const lg = poss.map((m) => o.behavior[tbl.moves[m].oppHead]), mx = Math.max(...lg);
        const e = lg.map((x) => Math.exp(x - mx)), z = e.reduce((a, b) => a + b, 0), p = e.map((x) => x / z);
        const kind = {};
        poss.forEach((m, i) => { const k = kindOf(m); kind[k] = +((kind[k] ?? 0) + p[i]).toFixed(5); });
        const i = poss.indexOf(mv), top = p.indexOf(Math.max(...p));
        if (i < 0) throw new Error('actual move missing from the possible set');
        behav.push({ lead: last === kPASS, n: poss.length, pAct: p[i], pTop: p[top], hit: top === i,
          H: -p.reduce((a, x) => a + (x > 0 ? x * Math.log(x) : 0), 0), brier: p.reduce((a, x) => a + x * x, 0) - 2 * p[i] + 1,
          kind, act: kindOf(mv) });
      }
    }
    history.push(mv);
    if (mv !== kPASS) {
      tbl.moves[mv].cards.forEach((c, r) => { hand[r] -= c; discard[r] += c; });
      if (handSize(hand) === 0) {
        result = turn === cpu ? 1 : 0;
        break;
      }
    }
    last = mv; turn = 1 - turn;
  }
  console.log('CAL ' + JSON.stringify({ opp: oppName, seed: SEED0 + g, result, behav, vals }));
}
function kindOf(m) {
  const c = tbl.moves[m].combo;
  return ['pass', 'single', 'pair', 'triple', 'fullhouse', 'bomb'][c] ?? (c <= 14 ? 'straight' : 'sisters+');
}
