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

// Small heraldic portraits with a shared palette and distinct headpieces.
const headpieces = {
  J: '<path fill="#b23245" d="M9 18Q9 5 31 10L34 16Z"/><path fill="#edbb55" d="M26 12Q27 1 37 3L32 10Z"/>',
  Q: '<path fill="#edbb55" d="M9 11L16 14 21 5 26 14 33 11 31 19H11Z"/><circle cx="21" cy="13" r="2" fill="#b23245"/>',
  K: '<path fill="#edbb55" d="M8 6L15 13 21 3 27 13 34 6 31 19H11Z"/><path fill="#b23245" d="M21 10L24 14 21 18 18 14Z"/>',
};

function cardArt(rank, suit) {
  if (rank === 'A' && suit === '♠') {
    return `<svg class="card-art" viewBox="0 0 42 56" aria-hidden="true">
      <path fill="currentColor" d="M21 3C17 14 1 19 1 32C1 43 13 46 19 37Q18 46 11 51H31Q24 46 23 37C29 46 41 43 41 32C41 19 25 14 21 3Z"/>
      <path fill="none" stroke="#e6b654" d="M21 11C17 19 5 23 5 32Q6 43 17 34M21 11C25 19 37 23 37 32Q36 43 25 34"/>
      <path fill="#e6b654" d="M21 18L23 26 30 28 23 30 21 38 19 30 12 28 19 26Z"/>
    </svg>`;
  }
  if (!headpieces[rank]) return `<span class="center-suit">${suit}</span>`;
  return `<svg class="card-art" viewBox="0 0 42 56" aria-hidden="true">
    <path fill="#192e50" d="M10 35Q5 12 21 12Q37 12 32 35L40 52H2Z"/>
    <path fill="#f4c897" d="M13 17H29V28Q21 42 13 28Z"/>
    <path stroke="#192e50" stroke-width="2" d="M15 22H19M23 22H27"/>
    ${headpieces[rank]}
    ${rank === 'K' ? '<path fill="#9c5934" d="M12 25L21 31 30 25 28 34 21 39 14 34Z"/>' : '<path stroke="#994435" d="M19 29H23"/>'}
    <path fill="currentColor" stroke="#edbb55" stroke-width="2" d="M2 52L5 38 12 35 21 44 30 35 37 38 40 52Z"/>
    <text x="21" y="52" text-anchor="middle" fill="#fff5d9" font-size="12">${suit}</text>
  </svg>`;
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
  el.dataset.rank = r;
  el.innerHTML =
    `<span class="corner tl"><span class="r">${r}</span><span class="s">${s}</span></span>` +
    cardArt(r, s) +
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
