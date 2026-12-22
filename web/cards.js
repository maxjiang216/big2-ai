import { numToIdx } from './rules.js';
// Drawing one playing card. Shared by the game and the review page.

export function rankLabel(n) {
  if (n === 1)  return 'A';
  if (n === 11) return 'J';
  if (n === 12) return 'Q';
  if (n === 13) return 'K';
  return String(n);
}

// suit string '0'=♠ '1'=♥ '2'=♣ '3'=♦
export function suitSymbol(s) {
  return ['♠', '♥', '♣', '♦'][Number(s)];
}

export function isRed(suit) {
  return suit === '1' || suit === '3';
}

const suitFiles = ['spades', 'hearts', 'clubs', 'diamonds'];
const rankFiles = { 1: 'ace', 11: 'jack', 12: 'queen', 13: 'king' };

export function makeCardEl(card, small, faceDown) {
  const el = document.createElement('div');
  el.className = 'card' + (small ? ' card-small' : '');

  if (faceDown) {
    el.classList.add('card-back');
    return el;
  }

  if (isRed(card.suit)) el.classList.add('red');
  if (card.selected)    el.classList.add('selected');

  const rank = rankLabel(card.number);
  el.dataset.rank = rank;
  const face = document.createElement('img');
  face.className = 'card-art';
  face.src = './deck/' + (rankFiles[card.number] ?? card.number) + '-' + suitFiles[card.suit] + '.svg';
  face.alt = rank + suitSymbol(card.suit);
  face.draggable = false;
  el.append(face);
  return el;
}

// Preview one legal combination on a rendered hand without changing selection.
export function previewHand(container, cards, counts) {
  const needed = counts?.slice();
  const fan = container.children[0];
  if (!fan) return;
  for (const [index, card] of cards.entries()) {
    const highlighted = !!needed && needed[numToIdx(card.number)]-- > 0;
    fan.children[index]?.classList.toggle('move-preview', highlighted);
  }
}
