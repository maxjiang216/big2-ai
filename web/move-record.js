const ranks = ['3','4','5','6','7','8','9','0','J','Q','K','A','2'];

const rank = value => value === 2 ? '2' : ranks[value - 3];

export function moveNotation(move) {
  if (!move.total) return '–';
  if (move.combo === 4) return rank(move.rank).repeat(3) + rank(move.aux).repeat(2);
  if (move.combo >= 6) {
    const copies = move.combo <= 14 ? 1 : move.combo <= 21 ? 2 : 3;
    const low = move.rank - move.total / copies + 1;
    const separator = move.rank - low === 1 ? "" : "-";
    return rank(low).repeat(copies) + separator + rank(move.rank).repeat(copies);
  }
  return move.cards.map((count, rank) => ranks[rank].repeat(count)).join('');
}

export function rankedMoves(info) {
  return (info?.candidates ?? []).slice().sort((a, b) =>
    (b.moveId === info.moveId) - (a.moveId === info.moveId) ||
    b.checked - a.checked || (b.value ?? -1) - (a.value ?? -1));
}

export function appendMove(entry, move) {
  for (const symbol of moveNotation(move)) {
    if (symbol === '-' || symbol === '–') {
      entry.append(symbol);
      continue;
    }
    const rank = document.createElement('span');
    rank.className = 'record-rank';
    rank.textContent = symbol;
    entry.append(rank);
  }
}

export function engineShortcut(event) {
  return event.key.toLowerCase() === 'l' && !event.repeat && !event.ctrlKey &&
    !event.metaKey && !event.altKey && !event.target.isContentEditable &&
    !['SELECT', 'TEXTAREA'].includes(event.target.tagName) &&
    (event.target.tagName !== 'INPUT' || event.target.type === 'checkbox');
}
