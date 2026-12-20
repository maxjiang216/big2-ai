'use strict';
// Review queue: judge suspicious self-play positions one at a time (review.html).
// Positions come from review-data.json, written by scripts/make_review.sh.
import { createReplay } from './replay.js';
import { makeCardEl } from './cards.js';
import { saveVerdict } from './verdicts.js';

const status = document.getElementById('review-status');
const replay = createReplay({ Big2, makeCardEl, saveVerdict });

async function main() {
  const r = await fetch('./review-data.json');
  if (!r.ok) { status.textContent = 'No positions yet. Run scripts/make_review.sh first.'; return; }
  const { games, items } = await r.json();
  await Big2.init();
  const show = (i) => {
    if (i >= items.length) {
      replay.close();
      status.textContent = `Done. You judged all ${items.length} positions.`;
      return;
    }
    const { game, at, why } = items[i];
    // A fresh copy: one game can supply several positions.
    const g = structuredClone(games[game]);
    replay.open(g.plies, g.result, {
      at, why, label: `Position ${i + 1} of ${items.length}`, onNext: () => show(i + 1),
    });
  };
  show(0);
}
main().catch((e) => { console.error(e); status.textContent = 'Could not load the review. See the browser console.'; });
