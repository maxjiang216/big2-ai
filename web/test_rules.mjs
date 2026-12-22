// The UI's hand-written rules (rules.js) must agree exactly with the engine's
// move table, for every move and every pair of moves.   node test_rules.mjs
import { readFileSync } from 'fs';
import assert from 'assert/strict';
import { playType, validPlay, idxToNum, numToIdx, countsFromCards, straightBetween } from './rules.js';

const { moves, max_deck: maxDeck } = JSON.parse(readFileSync(new URL('./az_moves.json', import.meta.url), 'utf8'));
const plays = moves.filter((m) => m.id !== 0);
const toCards = (counts) => counts.flatMap((n, r) =>
  Array.from({ length: n }, (_, s) => ({ number: idxToNum(r), suit: String(s) })));
const known = new Set(plays.map((m) => m.cards.join()));

// 1. The UI recognises every engine move, and allows it as a lead.
const type = new Map(plays.map((m) => [m.id, playType(toCards(m.cards))]));
const rejected = plays.filter((m) => !validPlay(type.get(m.id), [0, 0, 0]));
assert.deepEqual(rejected.map((m) => m.cards.join()), [], 'engine moves the UI rejects');
for (const m of plays) assert.deepEqual(countsFromCards(toCards(m.cards)), m.cards);

// 2. "x may be played on y" is the same relation in both.
const wrong = [];
for (const y of plays) {
  const beats = new Set(y.beating);
  for (const x of plays)
    if (validPlay(type.get(x.id), type.get(y.id)) !== beats.has(x.id)) wrong.push([x.id, y.id]);
}
assert.deepEqual(wrong.slice(0, 5), [], `${wrong.length} disagreements about what beats what`);

// 3. The UI accepts nothing the engine doesn't know: every possible selection of
// up to 6 cards, then every engine move with one card added, removed or swapped.
let checked = 0;
function check(counts) {
  checked++;
  const ok = playType(toCards(counts))[0] > 0;
  assert.equal(ok, known.has(counts.join()), `selection ${counts.join()}`);
}
(function every(r, left, counts) {
  if (r === 13) { if (left < 6) check(counts); return; }
  for (let n = 0; n <= Math.min(left, maxDeck[r]); ++n) every(r + 1, left - n, [...counts, n]);
})(0, 6, []);
for (const m of plays) {
  const near = [m.cards];
  for (let r = 0; r < 13; ++r) for (const d of [1, -1]) {
    const a = m.cards.slice(); a[r] += d; near.push(a);
    for (let q = 0; q < 13; ++q) { const b = a.slice(); b[q] -= d; near.push(b); }
  }
  for (const c of near)
    if (c.every((n, r) => n >= 0 && n <= maxDeck[r]) && c.some((n) => n > 0) && c.reduce((a, b) => a + b) <= 16) check(c);
}
console.log(`web rules: ALL PASS (${plays.length} moves, ${plays.length ** 2} pairs, ${checked} selections)`);


const counts = (ranks, copies) => countsFromCards(ranks.flatMap(number =>
  Array.from({ length: copies }, () => ({ number }))));
for (const [ranks, copies] of [[[3,4,5,6,7],1], [[3,4,5,6],2], [[3,4,5],3], [[2,3,4,5,6],1]]) {
  const available = counts(ranks,copies);
  const legal = plays.filter(move => move.cards.every((count,rank) => count <= available[rank]));
  const endpoints = counts([ranks[0], ranks.at(-1)],copies);
  const middle = numToIdx(ranks[1]);
  assert.deepEqual(straightBetween(endpoints,middle,legal)?.cards,available);
  assert.equal(straightBetween(endpoints,numToIdx(ranks[0]),legal),null);
  assert.equal(straightBetween(endpoints,middle,[]),null);
  assert.equal(straightBetween(counts([ranks[0],ranks[1],ranks.at(-1)],copies),middle,legal),null);
}
