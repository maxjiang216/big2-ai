const ranks = ['3','4','5','6','7','8','9','0','J','Q','K','A','2'];

export function moveNotation(move) {
  if (!move.total) return '–';
  if (move.combo >= 6) {
    const copies = move.combo <= 14 ? 1 : move.combo <= 21 ? 2 : 3;
    const prefix = ['S', 'D', 'T'][copies - 1];
    const low = move.rank - move.total / copies + 1;
    const rank = value => value === 2 ? '2' : ranks[value - 3];
    return prefix + rank(low) + rank(move.rank);
  }
  return move.cards.map((count, rank) => ranks[rank].repeat(count)).join('');
}

export function rankedMoves(info) {
  return (info?.candidates ?? []).slice().sort((a, b) =>
    (b.moveId === info.moveId) - (a.moveId === info.moveId) ||
    b.checked - a.checked || (b.value ?? -1) - (a.value ?? -1));
}
