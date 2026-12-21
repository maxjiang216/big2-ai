// node test_belief.mjs — belief.js decoding and the most-likely-hand DP.
import { RANK_MAX, atLeast, exactly, mostLikelyHand } from './belief.js';

let fail = 0;
const ok = (c, m) => { if (!c) { console.log('FAIL', m); fail++; } };
const OFF = RANK_MAX.map((_, r) => RANK_MAX.slice(0, r).reduce((a, b) => a + b, 0));

// Thermometer for a sure hand: 2 x '5', 1 x 'K', 1 x '2'.
const sure = new Array(48).fill(0);
const hand = new Array(13).fill(0); hand[2] = 2; hand[10] = 1; hand[12] = 1;
hand.forEach((c, r) => { for (let k = 0; k < c; ++k) sure[OFF[r] + k] = 1; });
const ml = mostLikelyHand(sure, 4, new Array(13).fill(4));
ok(ml && ml.counts.join() === hand.join(), `sure hand recovered: ${ml && ml.counts}`);

// Exact distributions sum to 1, even with a non-monotone input.
const noisy = Array.from({ length: 48 }, (_, i) => ((i * 37) % 11) / 10);
for (const p of exactly(noisy)) ok(Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-9 && p.every((x) => x >= 0), 'distribution');
for (const ge of atLeast(noisy)) for (let k = 1; k < ge.length; ++k) ok(ge[k] <= ge[k - 1], 'monotone');

// Size and caps are respected; brute force agrees on small cases.
for (let t = 0; t < 200; ++t) {
  const probs = Array.from({ length: 48 }, () => Math.random());
  const cap = RANK_MAX.map((m) => Math.floor(Math.random() * (m + 1)));
  const size = Math.floor(Math.random() * 5);
  const res = mostLikelyHand(probs, size, cap);
  const ex = exactly(probs);
  let best = -Infinity;
  const rec = (r, n, lp) => {
    if (r === 13) { if (n === size) best = Math.max(best, lp); return; }
    for (let c = 0; c <= cap[r] && n + c <= size; ++c) rec(r + 1, n + c, lp + Math.log(Math.max(ex[r][c], 1e-12)));
  };
  rec(0, 0, 0);
  if (best === -Infinity) { ok(res === null, 'no hand fits'); continue; }
  ok(res && Math.abs(res.logp - best) < 1e-9, `dp = brute force (${res && res.logp} vs ${best})`);
  ok(res.counts.reduce((a, b) => a + b, 0) === size && res.counts.every((c, r) => c <= cap[r]), 'size and caps');
}
console.log(fail ? `${fail} failures` : 'belief: all passed');
process.exit(fail ? 1 : 0);
