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

export function makeCardEl(card, small, faceDown) {
  const el = document.createElement('div');
  el.className = 'card' + (small ? ' card-small' : '');

  if (faceDown) {
    el.classList.add('card-back');
    return el;
  }

  if (isRed(card.suit)) el.classList.add('red');
  if (card.selected)    el.classList.add('selected');

  const r = rankLabel(card.number);
  const s = suitSymbol(card.suit);
  el.innerHTML =
    `<span class="corner tl"><span class="r">${r}</span><span class="s">${s}</span></span>` +
    `<span class="center-suit">${s}</span>` +
    `<span class="corner br"><span class="r">${r}</span><span class="s">${s}</span></span>`;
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
