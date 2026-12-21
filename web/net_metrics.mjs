// Health check for a net, run once per generation.
//   node net_metrics.mjs <model.onnx> <games> <seed0>   -> "NM {json}" per game
// Summarise one or more logs side by side with net_metrics_summary.py.
//
// Each game is normal self-play up to a random turn. There a legal move is forced,
// drawn evenly across first-instinct bands (not by how good it looks, which would
// select overestimates), and the hand is played out normally. That gives claimed
// against real win rates for moves the net likes and for moves it ignores. Half the
// time the draw is even across move classes instead. The usual move is also played
// out from the same deal, so class comparisons do not carry the luck of the deal.
import { readFileSync } from 'fs';
import ort from 'onnxruntime-node';
import { MoveTable, kPASS, kUs, handSize } from './engine.js';
import { Search } from './mcts.js';

const [MODEL, GAMES, SEED0] = [process.argv[2], +process.argv[3], +process.argv[4]];
const SIMS = 100, BANDS = [0.001, 0.01, 0.05, 0.2, 1.01];
const read = (f) => JSON.parse(readFileSync(new URL(f, import.meta.url), 'utf8'));
const tbl = new MoveTable(read('./az_moves.json')), series = read('./series_v_gen5.json');
const session = await ort.InferenceSession.create(MODEL, { intraOpNumThreads: 1, interOpNumThreads: 1 });

async function net(f, pts = [49, 49]) {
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
const feat = (hand, discard, oppSize, ours, tokens) =>
  ({ ourHand: hand, oppMax: tbl.oppMaxCounts(hand, discard), oppSize, ourSize: handSize(hand), ownerToMove: ours, tokens });
const root = (g) => ({ ourHand: g.hands[g.turn].slice(), discard: g.discard.slice(), oppSize: handSize(g.hands[1 - g.turn]), lastMove: g.last, side: kUs, myPts: 0, oppPts: 0 });
async function think(g, cfg, only = null) {
  const s = new Search(tbl, root(g), g.history, { sims: SIMS, ...cfg });
  for (let i = 0; i < SIMS; ++i) {
    const r = s.selectLeaf();
    if (r) s.applyEval(await net(r.feat));
    if (i === 0 && only !== null) { s.root.edges = s.root.edges.filter((e) => e.moveId === only); s.buildGroups(s.root); }
  }
  s.finalize();
  return s;
}
function apply(g, mv) {                        // true when the hand is over
  g.history.push(mv);
  if (mv !== kPASS) tbl.moves[mv].cards.forEach((c, r) => { g.hands[g.turn][r] -= c; g.discard[r] += c; });
  if (handSize(g.hands[g.turn]) === 0) return true;
  g.last = mv; g.turn = 1 - g.turn;
  return false;
}
const KINDS = ['pass', 'single', 'pair', 'triple', 'full house', 'bomb'];
const kindOf = (id) => KINDS[tbl.moves[id].combo] ?? (tbl.moves[id].combo <= 14 ? 'straight' : 'sisters+');
const usual = { seriesTable: series, convertNet: true };

for (let k = 0; k < GAMES; ++k) {
  let a = Math.imul(SEED0 + k + 1, 0x9e3779b9) | 0;
  const rng = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), a | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32; };
  const deck = tbl.maxDeck.flatMap((n, r) => new Array(n).fill(r));
  for (let i = deck.length - 1; i > 0; --i) { const j = Math.floor(rng() * (i + 1)); [deck[i], deck[j]] = [deck[j], deck[i]]; }
  const hands = [0, 16].map((o) => { const h = new Array(13).fill(0); for (let i = 0; i < 16; ++i) h[deck[o + i]]++; return h; });
  const g = { hands, discard: new Array(13).fill(0), history: [], turn: 0, last: kPASS };
  const at = Math.floor(rng() * 16);
  const out = { seed: SEED0 + k, probe: null, looks: [], opp: [], score: null };
  for (let ply = 0, over = false; !over; ++ply) {
    const s = await think(g, usual), x = s.explain();
    const searched = x.reason === 'search' && !out.probe;
    let mv = x.moveId;
    if (searched) {
      out.looks.push([x.candidates.length, x.candidates.filter((c) => c.visits === 0).length]);
      // What the waiting player predicts for this turn.
      const w = g.hands[1 - g.turn], size = handSize(g.hands[g.turn]);
      const poss = tbl.computePossibleMoves(w, g.discard, size, g.last, false);
      const { behavior: b } = await net(feat(w, g.discard, size, false, g.history));
      const lg = poss.map((m) => b[tbl.moves[m].oppHead]), mx = Math.max(...lg), e = lg.map((v) => Math.exp(v - mx)), z = e.reduce((p, q) => p + q, 0);
      out.opp.push([-Math.log(Math.max(e[poss.indexOf(mv)] / z, 1e-12)), -e.reduce((p, v) => p + (v > 0 ? (v / z) * Math.log(v / z) : 0), 0), Math.log(poss.length)].map((v) => +v.toFixed(4)));
      if (!out.score) {
        const f = feat(g.hands[g.turn], g.discard, handSize(w), true, g.history);
        const v = []; for (const p of [[0, 0], [45, 0], [0, 45]]) v.push((await net(f, p)).value);
        out.score = Math.max(...v) - Math.min(...v);
      }
      if (ply >= at && !out.probe) {
        const byClass = rng() < 0.5;
        const bands = byClass
          ? [...new Set(x.candidates.map((c) => kindOf(c.moveId)))].map((t) => x.candidates.filter((c) => kindOf(c.moveId) === t))
          : BANDS.map((hi, i) => x.candidates.filter((c) => c.prior < hi && c.prior >= (BANDS[i - 1] ?? 0))).filter((b) => b.length);
        const band = bands[Math.floor(rng() * bands.length)], pick = band[Math.floor(rng() * band.length)];
        // Claims on the plain hand-win scale: at first glance, and after 100 looks.
        const claim = async (id) => { const e = (await think(g, {}, id)).root.edges[0]; return { glance: e.child.nnValue, searched: e.child.value, noReply: e.fusedPass }; };
        const c = await claim(pick.moveId);
        out.probe = { prior: pick.prior, ...c, usual: pick.moveId === x.moveId, me: g.turn, kind: kindOf(pick.moveId), lead: g.last === kPASS, hand: handSize(g.hands[g.turn]), oppHand: handSize(w) };
        if (!out.probe.usual) {
          const u = await claim(x.moveId), h = { ...g, hands: g.hands.map((v) => v.slice()), discard: g.discard.slice(), history: g.history.slice() };
          for (let m = x.moveId; !apply(h, m);) m = (await think(h, usual)).bestMove();
          out.probe.ref = { kind: kindOf(x.moveId), glance: u.glance, searched: u.searched, real: h.turn === g.turn ? 1 : 0 };
        }
        mv = pick.moveId;
      }
    }
    over = apply(g, mv);
  }
  if (out.probe) out.probe.real = g.turn === out.probe.me ? 1 : 0;
  console.log('NM ' + JSON.stringify(out));
}
