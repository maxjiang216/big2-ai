const ranks = ['3','4','5','6','7','8','9','T','J','Q','K','A','2'];

export function moveNotation(move) {
  return move.total === 0 ? '–' :
    move.cards.map((count, rank) => ranks[rank].repeat(count)).join('');
}

export function rankedMoves(info) {
  return (info?.candidates ?? []).slice().sort((a, b) =>
    (b.moveId === info.moveId) - (a.moveId === info.moveId) ||
    b.checked - a.checked || (b.value ?? -1) - (a.value ?? -1));
}
