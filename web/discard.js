import { countsFromCards, idxToNum } from './rules.js';
import { makeCardEl } from './cards.js';

export function renderDiscard(discard, tableCards) {
  const onTable = countsFromCards(tableCards);
  const pile = discard.map((count, rank) => count - onTable[rank]);
  const total = pile.reduce((sum, count) => sum + count, 0);
  document.getElementById('discard-size').textContent = total + (total === 1 ? ' card' : ' cards');
  const ranks = document.getElementById('discard-ranks');
  if (!ranks.children.length) {
    for (let rank = 0; rank < pile.length; rank++) {
      const tile = document.createElement('div');
      tile.className = 'discard-rank';
      const card = makeCardEl({ number: idxToNum(rank), suit: '0' });
      card.setAttribute('aria-hidden', 'true');
      const count = document.createElement('span');
      count.className = 'discard-count';
      tile.append(card, count);
      ranks.append(tile);
    }
  }
  pile.forEach((count, rank) => {
    const tile = ranks.children[rank];
    tile.setAttribute('aria-label', tile.children[0].dataset.rank + ': ' + count + ' discarded');
    tile.children[1].textContent = String(count);
    tile.classList.toggle('empty', count === 0);
  });
}
