'use strict';
// The net's guess at the other player's hand (model.onnx output `opp_hand`, an
// auxiliary training head): for each rank r and k = 1..RANK_MAX[r], the chance that
// the opponent holds at least k cards of rank r. Pure functions, used by the replay.
//
// Rank index convention (matches the engine): 0='3' … 10='K', 11='A', 12='2'.

export const RANK_MAX = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 1];   // cards of each rank in the deck
const OFF = RANK_MAX.map((_, r) => RANK_MAX.slice(0, r).reduce((a, b) => a + b, 0));

/** [13][k] = P(holds >= k+1 of rank r), from the 48 thermometer outputs, made non-increasing in k. */
export function atLeast(probs48) {
  return RANK_MAX.map((m, r) => {
    const out = [];
    let prev = 1;
    for (let k = 0; k < m; ++k) {
      prev = Math.min(prev, Math.max(0, probs48[OFF[r] + k]));
      out.push(prev);
    }
    return out;
  });
}

/** [13][c] = P(holds exactly c of rank r), c = 0..RANK_MAX[r]. */
export function exactly(probs48) {
  return atLeast(probs48).map((ge) => {
    const p = [];
    for (let c = 0; c <= ge.length; ++c) p.push((c === 0 ? 1 : ge[c - 1]) - (c < ge.length ? ge[c] : 0));
    return p;
  });
}

/**
 * The single most likely hand: counts per rank maximizing the product of the per-rank
 * chances (the head predicts each rank on its own), with exactly `size` cards and at
 * most `cap[r]` of rank r (the cards the opponent could hold). Dynamic programme over
 * ranks x cards so far. Returns { counts:[13], logp } or null if no hand fits.
 */
export function mostLikelyHand(probs48, size, cap) {
  const ex = exactly(probs48);
  const NEG = -Infinity;
  // best[r][n]: best log-prob over ranks < r using n cards; from[r][n]: count chosen at r-1.
  const best = [new Array(size + 1).fill(NEG)];
  best[0][0] = 0;
  const from = [];
  for (let r = 0; r < 13; ++r) {
    const row = new Array(size + 1).fill(NEG), pick = new Array(size + 1).fill(-1);
    for (let n = 0; n <= size; ++n) {
      if (best[r][n] === NEG) continue;
      for (let c = 0; c <= Math.min(cap[r], RANK_MAX[r]) && n + c <= size; ++c) {
        const v = best[r][n] + Math.log(Math.max(ex[r][c], 1e-12));
        if (v > row[n + c]) { row[n + c] = v; pick[n + c] = c; }
      }
    }
    best.push(row);
    from.push(pick);
  }
  if (best[13][size] === NEG) return null;
  const counts = new Array(13).fill(0);
  for (let r = 12, n = size; r >= 0; --r) { counts[r] = from[r][n]; n -= counts[r]; }
  return { counts, logp: best[13][size] };
}

/** Expected number of cards of each rank. */
export function expectedCounts(probs48) {
  return atLeast(probs48).map((ge) => ge.reduce((a, b) => a + b, 0));
}
