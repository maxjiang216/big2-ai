import { countsFromCards, idxToNum } from './rules.js';
import { rankLabel } from './cards.js';

export function renderDiscard(discard, tableCards, page = document) {
  const onTable = countsFromCards(tableCards);
  const pile = discard.map((count, rank) => count - onTable[rank]);
  const total = pile.reduce((sum, count) => sum + count, 0);
  page.getElementById('discard-size').textContent = total + (total === 1 ? ' card' : ' cards');
  const ranks = page.getElementById('discard-ranks');
  if (!ranks.children.length) {
    for (let rank = 0; rank < pile.length; rank++) {
      const tile = page.createElement('div');
      tile.className = 'discard-rank';
      const card = page.createElement('span');
      card.className = 'discard-card';
      card.textContent = rankLabel(idxToNum(rank));
      const count = page.createElement('span');
      count.className = 'discard-count';
      tile.append(card, count);
      ranks.append(tile);
    }
  }
  pile.forEach((count, rank) => {
    const tile = ranks.children[rank];
    tile.children[1].textContent = String(count);
    tile.classList.toggle('empty', count === 0);
  });
}
