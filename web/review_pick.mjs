// Finds the oddest CPU decisions in self-play, for review.html.
//   node review_pick.mjs play <model.onnx> <games> <seed0>   -> one game per line
//   node review_pick.mjs pick <perReason> <files...>          -> review-data.json
import { readFileSync } from 'fs';
import { pathToFileURL } from 'url';
import { MoveTable, kPASS, kUs, handSize } from './engine.js';
import { Search } from './mcts.js';
import { probOfReply } from './replay.js';
import { idxToNum, sortHand, numToIdx } from './rules.js';

const read = (f) => JSON.parse(readFileSync(new URL(f, import.meta.url), 'utf8'));
const tbl = new MoveTable(read('./az_moves.json'));
const SIMS = 100;

export function rngFor(seed) {
  let a = Math.imul(seed, 0x9e3779b9) | 0;
  return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), a | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32; };
}
const counts = (cards) => { const h = new Array(13).fill(0); for (const c of cards) h[numToIdx(c.number)]++; return h; };

/** One self-play hand as replay plies. `evalNet(feat)` -> net outputs. */
export async function playGame(evalNet, seed, seriesTable, sims = SIMS) {
  const rng = rngFor(seed);
  const deck = tbl.maxDeck.flatMap((n, r) => Array.from({ length: n }, (_, s) => ({ number: idxToNum(r), suit: String(s) })));
  for (let i = deck.length - 1; i > 0; --i) { const j = Math.floor(rng() * (i + 1)); [deck[i], deck[j]] = [deck[j], deck[i]]; }
  const hands = [sortHand(deck.slice(0, 16)), sortHand(deck.slice(16, 32))];
  const discard = new Array(13).fill(0), history = [], plies = [];
  let turn = 0, last = kPASS, trick = [];
  for (;;) {
    const me = hands[turn], opp = hands[1 - turn];
    const s = new Search(tbl, { ourHand: counts(me), discard: discard.slice(), oppSize: opp.length, lastMove: last, side: kUs, myPts: 0, oppPts: 0 },
      history.slice(), { sims, seriesTable, convertNet: true });
    for (let i = 0; i < sims; ++i) { const r = s.selectLeaf(); if (r) s.applyEval(await evalNet(r.feat)); }
    s.finalize();
    const info = s.explain(), need = tbl.moves[info.moveId].cards.slice();
    const played = info.moveId === kPASS ? [] : me.filter((c) => need[numToIdx(c.number)]-- > 0);
    plies.push({ seat: turn, moveId: info.moveId, played, hands: hands.map((h) => h.slice()), trick, discard: discard.slice(), lastMove: last, history: history.slice(), info });
    for (const c of played) discard[numToIdx(c.number)]++;
    hands[turn] = me.filter((c) => !played.includes(c));
    history.push(info.moveId);
    if (!hands[turn].length) return { seed, winner: turn, loserRemaining: opp.length, plies };
    last = info.moveId; trick = played; turn = 1 - turn;
  }
}

/** Every searched decision of a game, with how odd it is by each measure. */
export function oddities(game) {
  const pc = (x) => `${Math.round(100 * x)}%`;
  const out = [];
  game.plies.forEach((p, at) => {
    const { info } = p;
    if (info.reason !== 'search') return;
    const chosen = info.candidates.find((c) => c.moveId === info.moveId);
    const odd = { random: [0, 'Nothing odd: a random position, for comparison.'] };
    const later = game.plies.slice(at + 1).find((q) => q.seat === p.seat);
    const lost = game.winner !== p.seat;
    if (later && info.value - later.info.value > 0.15)
      odd.drop = [info.value - later.info.value, `its estimate fell from ${pc(info.value)} to ${pc(later.info.value)} by its next turn.`];
    const next = game.plies[at + 1];
    const reply = next && chosen.replies.length ? probOfReply(chosen, next.moveId) : null;
    if (reply !== null && reply < 0.05)
      odd.surprised = [1 - reply, `it gave the reply that came next only ${reply < 0.01 ? 'under 1%' : pc(reply)}.`];
    if (chosen.prior < 0.1)
      odd.overruled = [1 - chosen.prior, `search overruled its instinct, which gave this move ${chosen.prior < 0.01 ? 'under 1%' : pc(chosen.prior)}.`];
    const top = info.candidates.filter((c) => c.visits >= 3 && c.value !== null).reduce((a, b) => (b.value > a.value ? b : a), chosen);
    if (chosen.value !== null && top.value - chosen.value > 0.08)
      odd.leftBetter = [top.value - chosen.value, `another move had a higher estimate, ${pc(top.value)} against ${pc(chosen.value)}.`];
    if (lost && info.value > 0.8)
      odd.overconfident = [info.value, `it gave itself ${pc(info.value)} and lost.`];
    const mv = tbl.moves[p.moveId], hand = counts(p.hands[p.seat]);
    if (mv.combo === 1) {
      const r = mv.cards.indexOf(1);
      const loose = info.candidates.some((c) => { const m = tbl.moves[c.moveId]; return m.combo === 1 && hand[m.cards.indexOf(1)] === 1; });
      if (hand[r] > 1 && loose) odd.brokeSet = [hand[r] + chosen.prior, 'it broke up matching cards while it had a loose single to play.'];
    }
    out.push({ at, odd });
  });
  return out;
}

const slim = (x) => (typeof x === 'number' ? +x.toFixed(4) : x);
/** Replay-ready copy of a game, seen with `seat` as the CPU. */
export function toReplay(game, seat) {
  return {
    result: { winner: game.winner === seat ? 'cpu' : 'player', loserRemaining: game.loserRemaining },
    plies: game.plies.map((p, i) => {
      const next = game.plies[i + 1]?.moveId;
      const candidates = p.info.candidates.map((c) => ({
        ...c, prior: slim(c.prior), value: slim(c.value),
        replies: c.replies.filter((r, k) => k < 5 || (c.moveId === p.moveId && r.members.some((m) => m.moveId === next)))
          .map((r) => ({ ...r, prob: slim(r.prob), value: slim(r.value), members: r.members.map((m) => ({ ...m, prob: slim(m.prob) })) })),
      }));
      const { seat: s, hands, ...rest } = p;
      return { ...rest, who: s === seat ? 'cpu' : 'player', cpuHand: hands[seat], playerHand: hands[1 - seat], cpuPts: 0, playerPts: 0, info: { ...p.info, candidates } };
    }),
  };
}

/** The `per` oddest positions by each measure, at most one per game and measure. */
export function pick(games, per, rng) {
  const all = games.flatMap((g, gi) => oddities(g).map((o) => ({ gi, ...o })));
  const used = new Set(), items = [];
  for (const kind of ['drop', 'surprised', 'overruled', 'leftBetter', 'overconfident', 'brokeSet', 'random']) {
    const from = new Set();
    const ranked = all.filter((o) => o.odd[kind]).map((o) => [kind === 'random' ? rng() : o.odd[kind][0], o]).sort((a, b) => b[0] - a[0]);
    for (const [, o] of ranked) {
      if (from.size >= per) break;
      if (from.has(o.gi) || used.has(`${o.gi}/${o.at}`)) continue;
      from.add(o.gi); used.add(`${o.gi}/${o.at}`);
      items.push({ ...o, kind, why: o.odd[kind][1] });
    }
  }
  for (let i = items.length - 1; i > 0; --i) { const j = Math.floor(rng() * (i + 1)); [items[i], items[j]] = [items[j], items[i]]; }
  const out = { games: [], items: [] }, index = new Map();
  for (const { gi, at, kind, why } of items) {
    const seat = games[gi].plies[at].seat, key = `${gi}/${seat}`;
    if (!index.has(key)) { index.set(key, out.games.length); out.games.push({ seed: games[gi].seed, ...toReplay(games[gi], seat) }); }
    out.items.push({ game: index.get(key), at, kind, why });
  }
  return out;
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [mode, ...args] = process.argv.slice(2);
  if (mode === 'play') {
    const ort = (await import('onnxruntime-node')).default;
    const session = await ort.InferenceSession.create(args[0], { intraOpNumThreads: 1, interOpNumThreads: 1 });
    const series = read('./series_v_gen5.json');
    const net = async (f) => {
      const tokens = BigInt64Array.from(f.tokens.slice(-65), BigInt), h = new Float32Array(48), o = new Float32Array(48);
      tbl.encodeExact(f.ourHand, h, 0);
      tbl.encodeThermo(f.oppMax, o, 0);
      const r = await session.run({
        tokens: new ort.Tensor('int64', tokens, [1, tokens.length]), hand: new ort.Tensor('float32', h, [1, 48]),
        oppmax: new ort.Tensor('float32', o, [1, 48]),
        sides: new ort.Tensor('float32', Float32Array.from([f.oppSize / 16, f.ourSize / 16, f.ownerToMove ? 1 : 0, 0, 0]), [1, 5]),
      });
      return { value: r.value.data[0], policy: r.policy.data, behavior: r.behavior.data, qa: r.qa.data };
    };
    for (let k = 0; k < +args[1]; ++k) console.log(JSON.stringify(await playGame(net, +args[2] + k, series)));
  } else {
    const games = args.slice(1).flatMap((f) => readFileSync(f, 'utf8').trim().split('\n').map((l) => JSON.parse(l)));
    process.stdout.write(JSON.stringify(pick(games, +args[0], rngFor(games.length))));
  }
}
