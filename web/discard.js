import { countsFromCards, idxToNum } from './rules.js';
import { rankLabel } from './cards.js';

export function renderDiscard(discard, tableCards) {
  const onTable = countsFromCards(tableCards);
  const pile = discard.map((count, rank) => count - onTable[rank]);
  const total = pile.reduce((sum, count) => sum + count, 0);
  document.getElementById('discard-size').textContent = total + (total === 1 ? ' card' : ' cards');
  document.getElementById('discard-ranks').textContent = total
    ? pile.flatMap((count, rank) => count > 0 ? [rankLabel(idxToNum(rank)) + ' × ' + count] : []).join(' · ')
    : 'No cards in the discard pile.';
}
