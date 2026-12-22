import { countsFromCards, idxToNum } from './rules.js';
import { rankLabel } from './cards.js';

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
      const card = document.createElement('span');
      card.className = 'discard-card';
      const label = document.createElement('span');
      label.textContent = rankLabel(idxToNum(rank));
      const spade = document.createElement('span');
      spade.className = 'discard-spade';
      spade.textContent = '♠';
      spade.setAttribute('aria-hidden', 'true');
      card.append(label, spade);
      const count = document.createElement('span');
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
