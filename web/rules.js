'use strict';
// Card rules as the UI applies them: what a selection of cards is, and whether it
// may be played on the current trick. Hand-written, so test_rules.mjs checks it
// against the engine's move table.

// ─── Engine rank mapping ────────────────────────────────────────────────────
// Engine rank order: index 0='3' … 7='10', 8='J', 9='Q', 10='K', 11='A', 12='2'.
export function numToIdx(n) {
  if (n === 1) return 11;  // Ace
  if (n === 2) return 12;  // deuce
  return n - 3;            // 3..13 -> 0..10
}
export function idxToNum(i) {
  if (i === 11) return 1;
  if (i === 12) return 2;
  return i + 3;
}
export function countsFromCards(cards) {
  const c = new Array(13).fill(0);
  for (const card of cards) c[numToIdx(card.number)]++;
  return c;
}

// Match only exact endpoints of one legal run. A click on either endpoint
// keeps the ordinary rank-toggle behavior.
export function straightBetween(selected, clickedRank, legalMoves) {
  if (selected[clickedRank]) return null;
  const ends = selected.flatMap((count, rank) => count ? [rank] : []);
  if (ends.length !== 2 || selected[ends[0]] !== selected[ends[1]]) return null;
  const copies = selected[ends[0]];
  if (copies > 3) return null;
  const indexForValue = value => value === 14 ? 11 : value === 2 || value === 15 ? 12 : value - 3;
  let match = null;
  for (const move of legalMoves) {
    if (move.combo < 6 || (move.combo <= 14 ? 1 : move.combo <= 21 ? 2 : 3) !== copies) continue;
    if (!move.cards[clickedRank]) continue;
    const low = indexForValue(move.rank - move.total / copies + 1);
    const high = indexForValue(move.rank);
    if (!(ends.includes(low) && ends.includes(high))) continue;
    if (match) return null;
    match = move;
  }
  return match;
}

// ─── Game Logic ───────────────────────────────────────────────────────────────

// Returns true if rank a strictly beats rank b in Big 2 order (3 < 4 < … < K < A < 2)
function trumps(a, b) {
  if (a === b) return false;
  if (a === 2) return true;
  if (a === 1) return b !== 2 && b !== 1;
  if (b === 2 || b === 1) return false;
  return a > b;
}

// Position in straight order: 3→1, 4→2, …, K→11, A→12, 2→13
function straightPos(n) {
  if (n >= 3) return n - 2;
  if (n === 1) return 12;
  return 13; // 2
}

// Sort hand ascending in Big 2 order (3 first, 2 last); returns a new array
export function sortHand(lst) {
  const sorted = [...lst];
  for (let i = sorted.length - 1; i > 0; i--) {
    for (let j = 0; j < i; j++) {
      if (trumps(sorted[j].number, sorted[j + 1].number)) {
        [sorted[j], sorted[j + 1]] = [sorted[j + 1], sorted[j]];
      }
    }
  }
  return sorted;
}

function allSame(lst) {
  return lst.every(c => c.number === lst[0].number);
}

function isAceBomb(lst) {
  return lst.length === 3 && lst.every(c => c.number === 1);
}

// Returns top-card number if sorted cards form a valid straight (length ≥ 5), else null.
// Handles normal consecutive order and 2 used as a low card (2,3,4,5,6).
// A,2,3,4,5 is INVALID per the rules.
function checkStraight(sorted) {
  const n = sorted.length;
  if (n < 5) return null;

  // Case 1: normal consecutive in straight-position order
  let ok = true;
  for (let i = 1; i < n; i++) {
    if (straightPos(sorted[i].number) !== straightPos(sorted[i - 1].number) + 1) {
      ok = false;
      break;
    }
  }
  if (ok) return sorted[n - 1].number;

  // Case 2: 2 used as low card → sorted = [3, 4, …, k, 2]
  // A,2,3,4,5 is excluded here because A cannot precede 2 in a low-2 straight.
  if (sorted[n - 1].number === 2) {
    let lowOk = true;
    for (let i = 0; i < n - 1; i++) {
      if (sorted[i].number !== i + 3) { lowOk = false; break; }
    }
    if (lowOk) return sorted[n - 2].number; // rank = highest non-2 card
  }
  return null;
}

// Returns rank of top pair if sorted cards form `pairs` consecutive pairs, else null.
function checkDoubleStraight(sorted, pairs) {
  const n = sorted.length;
  if (n !== pairs * 2) return null;
  for (let i = 0; i < n; i += 2) {
    if (sorted[i].number !== sorted[i + 1].number) return null;
  }
  for (let i = 2; i < n; i += 2) {
    if (straightPos(sorted[i].number) !== straightPos(sorted[i - 2].number) + 1) return null;
  }
  return sorted[n - 2].number;
}

// Returns rank of top triple if sorted cards form `triples` consecutive triples, else null.
// Triple Ace = bomb, so it may not appear in a triple straight.
function checkTripleStraight(sorted, triples) {
  const n = sorted.length;
  if (n !== triples * 3) return null;
  for (let i = 0; i < n; i += 3) {
    if (sorted[i].number !== sorted[i + 1].number || sorted[i + 1].number !== sorted[i + 2].number) return null;
    if (sorted[i].number === 1) return null; // triple ace is a bomb
  }
  for (let i = 3; i < n; i += 3) {
    if (straightPos(sorted[i].number) !== straightPos(sorted[i - 3].number) + 1) return null;
  }
  return sorted[n - 1].number;
}

// Returns the rank of the triple if sorted 5-card hand is a full house, else null.
// The triple may be aces (RULES.md), although AAA on its own is a bomb.
function checkFullHouse(sorted) {
  if (sorted.length !== 5) return null;
  // aaabb – triple at 0-2, pair at 3-4
  if (sorted[0].number === sorted[1].number && sorted[1].number === sorted[2].number &&
      sorted[3].number === sorted[4].number && sorted[0].number !== sorted[3].number) {
    return sorted[0].number;
  }
  // aabbb – pair at 0-1, triple at 2-4
  if (sorted[0].number === sorted[1].number &&
      sorted[2].number === sorted[3].number && sorted[3].number === sorted[4].number &&
      sorted[0].number !== sorted[2].number) {
    return sorted[2].number;
  }
  return null;
}

// Returns [type, length, rank]:
//   0 = fresh/empty  1 = single/straight  2 = pair/sisters
//   3 = triple/triple-straight  4 = bomb  5 = full house
//   [-1,-1,-1] = invalid selection
export function playType(lst) {
  const sorted = sortHand(lst);
  const n = sorted.length;

  if (n === 0) return [0, 0, 0];
  if (n === 1) return [1, 1, sorted[0].number];

  if (n === 2) {
    if (sorted[0].number === sorted[1].number) return [2, 1, sorted[0].number];
    return [-1, -1, -1];
  }

  if (n === 3) {
    if (allSame(sorted)) {
      return sorted[0].number === 1 ? [4, 0, 1] : [3, 1, sorted[0].number];
    }
    return [-1, -1, -1];
  }

  if (n === 4) {
    if (allSame(sorted)) return [4, 0, sorted[0].number]; // 4-of-a-kind bomb
    // A-bomb with one add-on: [x,A,A,A] or [A,A,A,2]
    if (isAceBomb(sorted.slice(0, 3)) || isAceBomb(sorted.slice(1, 4))) return [4, 1, 1];
    const ds = checkDoubleStraight(sorted, 2);
    if (ds !== null) return [2, 2, ds];
    return [-1, -1, -1];
  }

  if (n === 5) {
    // 4-of-a-kind bomb with one add-on
    if (allSame(sorted.slice(0, 4))) return [4, 1, sorted[0].number];
    if (allSame(sorted.slice(1, 5))) return [4, 1, sorted[1].number];
    const s = checkStraight(sorted);
    if (s !== null) return [1, 5, s];
    const fh = checkFullHouse(sorted);
    if (fh !== null) return [5, 0, fh];
    return [-1, -1, -1];
  }

  // n >= 6: check straight, then sisters, then triple straight
  const s = checkStraight(sorted);
  if (s !== null) return [1, n, s];
  if (n % 2 === 0) {
    const ds = checkDoubleStraight(sorted, n / 2);
    if (ds !== null) return [2, n / 2, ds];
  }
  if (n % 3 === 0) {
    const ts = checkTripleStraight(sorted, n / 3);
    if (ts !== null) return [3, n / 3, ts];
  }
  return [-1, -1, -1];
}

// Returns true if the play described by `type` is legal on the trick `ct`
// (both are playType() results; ct = [0,0,0] when leading).
export function validPlay(type, ct) {
  if (type[0] === -1) return false;
  if (type[0] === 0) return false;   // empty selection is not a play (use Pass)
  if (ct[0] === 0) return true;                                                        // fresh trick
  if (ct[0] === type[0] && ct[1] === type[1] && trumps(type[2], ct[2])) return true;  // same type+len, higher rank
  if (type[0] === 4 && !(ct[0] === 4 && !trumps(type[2], ct[2]))) return true;        // bomb beats non-bomb or lower bomb
  return false;
}
