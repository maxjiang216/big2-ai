'use strict';
// "What if the CPU had played your hand": the same deal and first mover, with the
// CPU in both seats, each seeing only what that seat would. Returns the plies in the
// form cardgame.js records them, so the replay can show them.
import { countsOf, requestForPly } from './replay.js';

/** Points the winner scores when the loser is left with `remaining` cards. */
export function handPoints(remaining) {
  const bonus = { 16: 50, 15: 40, 14: 30, 13: 20 }[remaining] ?? 0;
  return bonus || remaining;   // a high card-count bonus replaces the count
}

/** Points from the human's side: positive if they won. */
export const signedPoints = (result) => (result.winner === 'player' ? 1 : -1) * result.points;

const rankOf = (c) => countsOf([c]).indexOf(1);

/**
 * `first` is the first ply of the played hand. `search(request)` resolves to the
 * worker's move info; `cardsFor(moveId)` gives 13 rank counts. Resolves to
 * { plies, result }, or null once `cancelled()` is true.
 */
export async function simulateHand(first, { search, cardsFor, cancelled = () => false }) {
  const hands = { player: first.playerHand.slice(), cpu: first.cpuHand.slice() };
  const discard = new Array(13).fill(0), history = [], plies = [];
  let who = first.who, lastMove = 0, trick = [];
  for (;;) {
    const ply = {
      who, playerHand: hands.player.slice(), cpuHand: hands.cpu.slice(), trick,
      discard: discard.slice(), lastMove, history: history.slice(),
      mode: first.mode, playerPts: first.playerPts, cpuPts: first.cpuPts,
    };
    const info = await search(requestForPly(ply));
    if (cancelled()) return null;
    const need = cardsFor(info.moveId).slice(), played = [];
    hands[who] = hands[who].filter((c) => {
      const r = rankOf(c);
      if (!need[r]) return true;
      --need[r]; ++discard[r]; played.push(c);
      return false;
    });
    if (need.some((n) => n > 0)) throw new Error(`simulation: move ${info.moveId} is not in the hand`);
    plies.push({ ...ply, moveId: info.moveId, played, info });
    history.push(info.moveId);
    lastMove = info.moveId;   // a pass is 0: the other player leads
    trick = played;
    const other = who === 'player' ? 'cpu' : 'player';
    if (!hands[who].length) {
      const remaining = hands[other].length;
      return { plies, result: { winner: who, loserRemaining: remaining, points: handPoints(remaining) } };
    }
    who = other;
  }
}

/**
 * The simulated game's reasoning for the human's turns applies to the played hand
 * for as long as the two games had the same moves.
 */
export function shareAnalyses(played, simulated) {
  const key = (p) => `${p.who}:${p.history.join(',')}`;
  const sim = new Map(simulated.map((p) => [key(p), p.info]));
  for (const p of played) {
    const info = p.who === 'player' && sim.get(key(p));
    if (info && !p.analyses?.length) p.analyses = [{ label: 'CPU in your seat', info }];
  }
}
