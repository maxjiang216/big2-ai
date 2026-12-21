// Node test for the replay's search summaries (no model needed: a fixed-seed
// pseudo-random evaluator stands in for the net).  node test_replay.mjs
import { readFileSync } from 'fs';
import assert from 'assert/strict';
import { MoveTable, kPASS, kUs, handSize, azTransition } from './engine.js';
import { Search } from './mcts.js';
import { cardCounts, moveLabel, probOfReply, requestForPly } from './replay.js';

const tbl = new MoveTable(JSON.parse(readFileSync(new URL('./az_moves.json', import.meta.url), 'utf8')));
let seed = 7;
const rnd = () => { seed = (Math.imul(seed, 1103515245) + 12345) >>> 0; return seed / 2 ** 32; };
const fakeNet = () => ({
  value: rnd(),
  policy: Float32Array.from({ length: 138 }, rnd),
  behavior: Float32Array.from({ length: 458 }, rnd),
  qa: Float32Array.from({ length: 458 }, rnd),
});
function search(hand, oppSize, lastMove, sims) {
  const st = { ourHand: hand, discard: new Array(13).fill(0), oppSize, lastMove, side: kUs };
  const s = new Search(tbl, st, lastMove === kPASS ? [] : [lastMove], { sims });
  for (let i = 0; i < sims; ++i) { const r = s.selectLeaf(); if (r) s.applyEval(fakeNet()); }
  s.finalize();
  return s;
}
function randomHand(n) {
  const deck = tbl.maxDeck.flatMap((k, r) => new Array(k).fill(r));
  const hand = new Array(13).fill(0);
  for (let i = 0; i < n; ++i) hand[deck.splice(Math.floor(rnd() * deck.length), 1)[0]]++;
  return hand;
}

// Labels: all distinct, and spot checks of each family.
assert.equal(new Set(tbl.moves.map(moveLabel)).size, tbl.numMoves);
const labelOf = (combo, rank, aux) => moveLabel(tbl.moves[tbl.moveIdFor(combo, rank, aux)]);
assert.equal(labelOf(6, 6, 0), 'Straight 2-6');
assert.equal(labelOf(14, 15, 0), 'Straight 3-2');
assert.equal(labelOf(15, 4, 0), 'Sisters 33-44');
assert.equal(labelOf(4, 14, 3), 'Full house AAA+33');
assert.equal(labelOf(2, 10, 0), 'Pair 10 10');
assert.equal(labelOf(5, 14, 0), 'Bomb AAA');
assert.equal(labelOf(5, 3, 4), 'Bomb 3333+4');

const reasons = new Set();
for (let g = 0; g < 150; ++g) {
  const hand = randomHand(1 + Math.floor(rnd() * 16));
  const oppSize = 1 + Math.floor(rnd() * 16);
  const leads = tbl.computeLegalMoves(randomHand(16), kPASS);
  const last = g % 2 ? leads[Math.floor(rnd() * leads.length)] : kPASS;
  const s = search(hand, oppSize, last, 60);
  const x = s.explain();
  reasons.add(x.reason);
  assert.equal(x.moveId, s.bestMove());
  assert.deepEqual(structuredClone(x), x);          // must survive postMessage
  if (x.reason === 'finish') { assert.equal(tbl.moves[x.moveId].total, handSize(hand)); continue; }
  assert.ok(x.candidates.some((c) => c.moveId === x.moveId));
  if (x.reason === 'search') assert.equal(x.candidates[0].visits, Math.max(...x.candidates.map((c) => c.visits)));
  for (const c of x.candidates) {
    assert.equal(c.value === null, c.visits === 0);
    if (!c.replies.length) continue;
    // Replies are a probability distribution covering every plausible reply.
    assert.ok(Math.abs(c.replies.reduce((t, r) => t + r.prob, 0) - 1) < 1e-6);
    const after = azTransition(tbl, s.root.st, c.moveId);
    for (const m of tbl.computePossibleMoves(after.ourHand, after.discard, oppSize, after.lastMove, false))
      assert.ok(probOfReply(c, m) !== null);
  }
}
// Lead the 2 (unbeatable, opponent too short for a bomb), then go out on the 3.
const proven = search([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], 2, kPASS, 20).explain();
assert.equal(moveLabel(tbl.moves[proven.moveId]), 'Single 2');
reasons.add(proven.reason);
// Saved game 2026-12-20, ply 6: answering Single 7 with 44 55 J AAA, the bomb AAA+J
// cannot be beaten and leaves Sisters 44-55 to go out. Plain search had played the J
// (49 visits to 48). The proof must hold on a response, not only on a lead.
{
  const st = { ourHand: [0, 2, 2, 0, 0, 0, 0, 0, 1, 0, 0, 3, 0], discard: [1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
               oppSize: 14, lastMove: 5, side: kUs };
  const s = new Search(tbl, st, [341, 0, 1, 2, 4, 5], { sims: 100 });
  for (let i = 0; i < 100; ++i) { const r = s.selectLeaf(); if (r) s.applyEval(fakeNet()); }
  s.finalize();
  const x = s.explain();
  assert.equal(x.reason, 'forced-win');
  assert.equal(moveLabel(tbl.moves[x.moveId]), 'Bomb AAA+J');
}
// Saved game 2026-12-20 (hand 3), ply 11: leading 7777 9 Q 2 against 10 cards. The 2
// can be bombed (3333 / 5555 / 6666), but 7777+9 beats any of those and the Q goes
// out: a proven win with one move they could answer. The search had advised the 9
// by visits. (The 9 is proven too; preferring the 2 needs the opponent model.)
{
  const st = { ourHand: [0, 0, 0, 0, 4, 0, 1, 0, 0, 1, 0, 0, 1], discard: [0, 2, 0, 0, 0, 3, 0, 1, 3, 1, 3, 2, 0],
               oppSize: 10, lastMove: kPASS, side: kUs };
  const s = new Search(tbl, st, [31, 34, 0, 15, 24, 25, 0, 8, 10, 11, 0], { sims: 100 });
  for (let i = 0; i < 100; ++i) { const r = s.selectLeaf(); if (r) s.applyEval(fakeNet()); }
  s.finalize();
  const x = s.explain();
  assert.equal(x.reason, 'forced-win');
  assert.ok(['Single 9', 'Single 2'].includes(moveLabel(tbl.moves[x.moveId])));
  assert.equal(s.forcedWin(st, 0).move, -1);   // not provable with unbeatable moves only
}
for (const r of ['finish', 'forced-win', 'solver', 'only-move', 'search']) assert.ok(reasons.has(r), `never saw ${r}`);

// A human turn is analysed from the human's side only.
const req = requestForPly({
  who: 'player', playerHand: [{ number: 1, suit: '0' }, { number: 2, suit: '0' }],
  cpuHand: [{ number: 3, suit: '0' }], discard: [], lastMove: 0, history: [], playerPts: 10, cpuPts: 20,
}, 100);
assert.deepEqual(req.hand, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]);
assert.deepEqual([req.oppCount, req.myPts, req.oppPts], [1, 10, 20]);

// Card counts: hand + played + unseen is the whole deck, from the mover's side only.
const seen = cardCounts({
  who: 'cpu', cpuHand: [{ number: 3, suit: '0' }, { number: 1, suit: '0' }], playerHand: [{ number: 2, suit: '0' }],
  discard: [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0], lastMove: 0, history: [], playerPts: 0, cpuPts: 0,
});
assert.deepEqual(seen.map((c) => c.hand + c.played + c.unseen), tbl.maxDeck);
assert.deepEqual([seen[0].unseen, seen[11].unseen, seen[12].unseen], [1, 1, 1]);
console.log('web replay: ALL PASS');
