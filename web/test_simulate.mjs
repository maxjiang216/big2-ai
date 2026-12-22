// Node test for the "CPU plays your hand" simulation (no model).  node test_simulate.mjs
import { readFileSync } from 'fs';
import assert from 'assert/strict';
import { MoveTable, kPASS } from './engine.js';
import { simulateHand, shareAnalyses, handPoints, signedPoints } from './simulate.js';

const tbl = new MoveTable(JSON.parse(readFileSync(new URL('./az_moves.json', import.meta.url), 'utf8')));
const card = (number) => ({ number, suit: '0' });
let seed = 3;
const rnd = () => { seed = (Math.imul(seed, 1103515245) + 12345) >>> 0; return seed / 2 ** 32; };
const search = async (req) => {
  const legal = tbl.computeLegalMoves(req.hand, req.lastMove);
  return { moveId: legal[Math.floor(rnd() * legal.length)] ?? kPASS };
};
const cardsFor = (id) => tbl.moves[id].cards;

assert.deepEqual([12, 13, 16].map(handPoints), [12, 20, 50]);
for (let g = 0; g < 200; ++g) {
  const deck = tbl.maxDeck.flatMap((n, r) => new Array(n).fill(r === 11 ? 1 : r === 12 ? 2 : r + 3));
  for (let i = deck.length - 1; i > 0; --i) { const j = Math.floor(rnd() * (i + 1)); [deck[i], deck[j]] = [deck[j], deck[i]]; }
  const first = { who: g % 2 ? 'cpu' : 'player', playerHand: deck.slice(0, 16).map(card),
                  cpuHand: deck.slice(16, 32).map(card), playerPts: 0, cpuPts: 0 };
  const { plies, result } = await simulateHand(first, { search, cardsFor });
  assert.equal(plies[0].who, first.who);
  const out = (who) => plies.filter((p) => p.who === who).reduce((t, p) => t + p.played.length, 0);
  const loser = result.winner === 'player' ? 'cpu' : 'player';
  assert.equal(out(result.winner), 16);
  assert.equal(16 - out(loser), result.loserRemaining);
  assert.equal(signedPoints(result) > 0, result.winner === 'player');
  const copy = plies.map(({ info, analyses, ...p }) => ({ ...p }));
  shareAnalyses(copy, plies);
  for (const p of copy) assert.equal(!!p.analyses, p.who === 'player');
}
assert.equal(await simulateHand({ who: 'player', playerHand: [card(3)], cpuHand: [card(4)] },
  { search, cardsFor, cancelled: () => true }), null);
console.log('web simulate: ALL PASS');
