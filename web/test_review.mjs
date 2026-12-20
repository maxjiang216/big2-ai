// Review queue: positions are legal, consistent and correctly labelled. A fixed-seed
// pseudo-random net stands in for the real one.  node test_review.mjs
import { readFileSync } from 'fs';
import assert from 'assert/strict';
import { MoveTable } from './engine.js';
import { numToIdx } from './rules.js';
import { requestForPly } from './replay.js';
import { oddities, pick, playGame, rngFor } from './review_pick.mjs';

const tbl = new MoveTable(JSON.parse(readFileSync(new URL('./az_moves.json', import.meta.url), 'utf8')));
const rnd = rngFor(3);
const net = async () => ({
  value: rnd(), policy: Float32Array.from({ length: 138 }, rnd),
  behavior: Float32Array.from({ length: 458 }, () => 8 * rnd()), qa: Float32Array.from({ length: 458 }, rnd),
});
const games = [];
for (let i = 0; i < 12; ++i) games.push(await playGame(net, i + 1, null, 40));

const { games: out, items } = pick(games, 3, rngFor(1));
const kinds = new Set(items.map((x) => x.kind));
assert.ok(kinds.has('random') && kinds.size >= 5, `only ${[...kinds]}`);
assert.equal(new Set(items.map((x) => `${out[x.game].seed}/${x.at}`)).size, items.length);
for (const { game, at } of items) {
  const g = out[game], p = g.plies[at];
  assert.equal(p.who, 'cpu');                    // the judged player is always shown as the CPU
  const req = requestForPly(p, 1);
  assert.ok(tbl.computeLegalMoves(req.hand, req.lastMove).includes(p.moveId));
  const last = g.plies.at(-1), left = (last.who === 'cpu' ? last.cpuHand : last.playerHand).length;
  assert.equal(last.played.length, left);        // the last move empties the winner's hand
  assert.equal(g.result.winner, last.who);
  for (const q of g.plies) {                     // no card is ever in two places or lost
    const seen = q.discard.slice();
    for (const c of [...q.cpuHand, ...q.playerHand]) seen[numToIdx(c.number)]++;
    assert.equal(seen.reduce((a, b) => a + b, 0), 32);
    assert.ok(seen.every((n, r) => n <= tbl.maxDeck[r]));
  }
}
for (const g of games) for (const { at, odd } of oddities(g)) {
  const p = g.plies[at];
  if (odd.overconfident) assert.ok(g.winner !== p.seat && p.info.value > 0.8);
  if (odd.brokeSet) assert.equal(p.played.length, 1);
}
console.log('web review: ALL PASS');
